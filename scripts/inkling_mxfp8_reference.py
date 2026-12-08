#!/usr/bin/env python3
"""Execute pinned original-model MXFP8 block source with a CPU Torch adapter.

Only the upstream _mxfp8_block function body is compiled. Its arithmetic and
bitwise scale algorithm remain unchanged; the adapter supplies tensor syntax
and Torch's independent E4M3FN conversion. This does not execute or qualify the
actual CUDA kernel, and does not import candidate MLX/Rust code.
"""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch


class Tensor:
    def __init__(self, data):
        self.data = data

    def to(self, dtype, bitcast=False):
        return Tensor(self.data.view(dtype) if bitcast else self.data.to(dtype))

    def __getitem__(self, index):
        return Tensor(self.data[index])


def unwrap(value):
    return value.data if isinstance(value, Tensor) else value


def binary(operation):
    return lambda self, other: Tensor(operation(self.data, unwrap(other)))


for name, operation in {
    "__add__": torch.add, "__mul__": torch.mul, "__and__": torch.bitwise_and,
    "__lshift__": torch.bitwise_left_shift, "__rshift__": torch.bitwise_right_shift,
    "__le__": torch.le, "__eq__": torch.eq, "__ne__": torch.ne,
}.items():
    setattr(Tensor, name, binary(operation))


def where(condition, left, right):
    return Tensor(torch.where(unwrap(condition), unwrap(left), unwrap(right)))


def bound(operation):
    def apply(left, right, **kwargs):
        left = unwrap(left)
        right = torch.as_tensor(unwrap(right), dtype=left.dtype)
        return Tensor(operation(left, right))
    return apply


def load_kernel(source_root):
    """Load the unchanged original block body for independent reference tools."""
    manifest = json.loads((source_root / "source.json").read_text())
    if manifest["revision"] != "0c1634b03aa5c6976f098485b0da6050db7c4514":
        raise ValueError("incorrect original-model kernel source revision")
    source_name = "vllm/models/inkling2/nvidia/ops/mxfp8.py"
    source = source_root / source_name
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if sha != manifest["files"][source_name]:
        raise ValueError("kernel source identity mismatch")
    module = ast.parse(source.read_text())
    function = next(node for node in module.body
                    if isinstance(node, ast.FunctionDef) and node.name == "_mxfp8_block")
    function.decorator_list = []
    interface = SimpleNamespace(
        max=lambda x, axis: Tensor(torch.max(x.data, dim=axis).values),
        abs=lambda x: Tensor(torch.abs(x.data)),
        full=lambda shape, value, dtype: Tensor(torch.full(shape, value, dtype=dtype)),
        float32=torch.float32, int32=torch.int32, float8e4nv=torch.float8_e4m3fn,
        where=where, minimum=bound(torch.minimum), maximum=bound(torch.maximum),
        PropagateNan=SimpleNamespace(ALL="all"),
    )
    namespace = {"tl": interface,
                 "tldevice": SimpleNamespace(rcp_rn=lambda x: Tensor(torch.reciprocal(x.data)))}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["_mxfp8_block"], manifest, source_name, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    quantize, manifest, source_name, sha = load_kernel(args.source_root)
    torch.set_num_threads(1)
    rows = [("zeros", [0.] * 32), ("negative-zero", [-0.] * 32)]
    levels = [0., -0., .0009765625, -.0009765625, .001953125, -.001953125,
              .015625, -.015625, 1., -1., 1.0625, -1.0625, 240., -240., 448., -448.]
    for width in (32, 64, 128):
        for exponent in (-40, -12, -1, 0, 7, 40):
            rows.append((f"levels-{width}-{exponent}",
                         [levels[i % len(levels)] * 2.**exponent for i in range(width)]))
        for peak in (224., 448., 449., 896.):
            rows.append((f"scale-boundary-{width}-{peak}",
                         [peak if i % 32 == 0 else math.sin(i) for i in range(width)]))
    output = []
    for dtype in (torch.float32, torch.bfloat16):
        for name, row in rows:
            x = torch.tensor(row, dtype=dtype).float().reshape(-1, 32)
            values, exponents = quantize(Tensor(x))
            values, exponents = values.data, exponents.data
            decoded = values.float() * torch.exp2(exponents.float() - 127)[:, None]
            # Independent analytical check from upstream test_moe.py. Zero
            # blocks use the kernel's explicitly represented exponent zero.
            block_max = x.abs().amax(-1)
            expected = (torch.ceil(torch.log2(block_max / 448)) + 127).clamp(0, 254)
            if not torch.equal(exponents.float(), expected):
                raise ValueError(f"source block scale disagrees with upstream analytical test: {name}")
            fields = [name + "-" + str(dtype).removeprefix("torch."),
                      str(dtype).removeprefix("torch.")]
            fields.extend(",".join(map(repr, value.flatten().tolist()))
                          for value in (x, values.view(torch.uint8), exponents, values.float(), decoded))
            output.append("\t".join(fields))
    args.output.mkdir(parents=True, exist_ok=True)
    fixture = args.output / "inkling-original-mxfp8-activation.tsv"
    fixture.write_text("# name\tdtype\tinput\tvalue_bytes\tscale_bytes\tvalues\tdecoded\n"
                       + "\n".join(output) + "\n")
    provenance = {"repository": manifest["repository"], "revision": manifest["revision"],
                  "kernel_source": source_name, "kernel_sha256": sha,
                  "fixture_sha256": hashlib.sha256(fixture.read_bytes()).hexdigest(),
                  "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "torch_version": torch.__version__, "cases": len(output),
                  "scope": "Unchanged upstream block body executed through CPU tensor adapter; actual GPU kernel, routing, projections and full model remain unverified"}
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance))


if __name__ == "__main__":
    main()
