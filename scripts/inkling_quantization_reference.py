#!/usr/bin/env python3
"""Generate original-contract NVFP4 references using unchanged Four Over Six.

Reference tooling only; production Rust never imports Python. Supply the pinned
upstream source and hash-verified original hf_quant_config.json explicitly.
Package namespaces bypass optional CUDA/model imports, without substituting any
numerical implementation. The original BF16 diagnostic fixtures are untouched.
"""

import argparse
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
import types


REVISION = "dadfad6901d473a734fe71e0b082e70ee993e23a"
METADATA_SHA256 = "7c656207d3ce37879c7be209a036b0dde43bf01f78159bff06880b868ed57143"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_reference(source):
    root = source / "src/fouroversix"
    for name, relative in [
        ("fouroversix", ""),
        ("fouroversix.kernels", "kernels"),
        ("fouroversix.quantize", "quantize"),
        ("fouroversix.quantize.pytorch", "quantize/pytorch"),
    ]:
        package = types.ModuleType(name)
        package.__path__ = [str(root / relative)]
        sys.modules[name] = package
    return (
        importlib.import_module("fouroversix.quantize.pytorch.reference"),
        importlib.import_module("fouroversix.utils"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if digest(args.metadata) != METADATA_SHA256:
        raise ValueError("original checkpoint quantization metadata hash mismatch")
    if args.source.name != "fouroversix-" + REVISION:
        raise ValueError("reference source must match pinned revision")
    metadata = json.loads(args.metadata.read_text())
    nv_group = metadata["model"]["parameter_groups"][2]
    expected = {
        "amax_type": "per_token", "block_size": 16, "format": "nvfp4_e2m1",
        "rounding": "nearest", "scale_dtype": "float8_e4m3fn",
        "scale_selection_rule": "fouroversix_mae",
    }
    if nv_group["required_activation_quantization"] != expected:
        raise ValueError("original NVFP4 activation contract changed")
    reference, enums = load_reference(args.source)
    import torch

    torch.set_num_threads(1)
    cases = []
    # Every row is passed independently: upstream otherwise computes a
    # tensor-wide amax, while this checkpoint explicitly requires per-token.
    base = [0., -0., .25, -.25, .5, -.5, .75, -.75,
            1., -1., 1.5, -1.5, 2., -2., 3., -3., 4., -4., 5., -5., 6., -6.]
    rows = [("zero", [0.] * 32), ("signed_zero", [-0.] * 32)]
    for width in (16, 32, 64, 128):
        for exponent in (-12, -3, 0, 7, 12):
            rows.append((f"levels-{width}-{exponent}",
                         [base[i % len(base)] * 2.**exponent for i in range(width)]))
        rows.append((f"mixed-{width}",
                     [math.sin(i * 1.317) * (1 + i % 7) for i in range(width)]))
        rows.append((f"outlier-{width}",
                     [64. if i == 0 else math.cos(i) * .125 for i in range(width)]))
    for dtype in (torch.float32, torch.bfloat16):
        for name, row in rows:
            x = torch.tensor([row], dtype=dtype)
            packed, scales, amax = reference.quantize(
                x, fp4_format=enums.DataType.nvfp4,
                scale_rule=enums.ScaleRule.mae,
                round_style=enums.RoundStyle.nearest,
                use_blackwell_scale_layout=False,
            )
            # This decode is a transparent interpretation of reference bytes,
            # not a candidate implementation of the scale-selection algorithm.
            codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(1, -1)
            table = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.,
                                  -0., -.5, -1., -1.5, -2., -3., -4., -6.])
            decoded = (table[codes.long()].reshape(-1, 16)
                       * scales.float().reshape(-1, 1) * amax.float() / 1536).reshape_as(x)
            if not torch.isfinite(decoded).all():
                raise ValueError(f"reference produced nonfinite output: {name}")
            cases.append({
                "name": name + "-" + str(dtype).removeprefix("torch."),
                "input_dtype": str(dtype).removeprefix("torch."),
                "input": x.float().flatten().tolist(),
                "amax": amax.item(), "packed": packed.flatten().tolist(),
                "scale_bytes": scales.view(torch.uint8).flatten().tolist(),
                "scales": scales.float().flatten().tolist(),
                "decoded": decoded.flatten().tolist(),
            })
    result = {
        "contract": expected, "reference_revision": REVISION,
        "global_decode_denominator": 1536,
        "scale_rule_mapping": "checkpoint fouroversix_mae -> upstream ScaleRule.mae",
        "per_token_adapter": "one upstream quantize call per input row",
        "blackwell_scale_layout": False, "cases": cases,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    fixture = args.output / "inkling-original-nvfp4-activation.json"
    fixture.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tsv = args.output / "inkling-original-nvfp4-activation.tsv"
    with tsv.open("w") as output:
        output.write("# name\tdtype\tinput\tamax\tpacked\tscale_bytes\tscales\tdecoded\n")
        for case in cases:
            fields = [case["name"], case["input_dtype"],
                      ",".join(map(repr, case["input"])), repr(case["amax"])]
            fields.extend(",".join(map(repr, case[key]))
                          for key in ("packed", "scale_bytes", "scales", "decoded"))
            output.write("\t".join(fields) + "\n")
    files = [p for p in args.source.glob("src/fouroversix/**/*.py")
             if p.name in {"reference.py", "fp6.py", "utils.py", "constants.py"}]
    provenance = {
        "repository": "https://github.com/mit-han-lab/fouroversix",
        "revision": REVISION, "torch_version": torch.__version__,
        "metadata_sha256": digest(args.metadata), "script_sha256": digest(Path(__file__)),
        "source_sha256": {str(p.relative_to(args.source)): digest(p) for p in sorted(files)},
        "fixture_sha256": digest(fixture), "cases": len(cases),
        "tsv_sha256": digest(tsv),
        "scope": "Independent NVFP4 activation reference; no candidate conformance or model qualification asserted",
        "mxfp8": "Unverified: pinned Four Over Six reference has no MXFP8 data type",
    }
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"cases": len(cases), "fixture_sha256": digest(fixture)}))


if __name__ == "__main__":
    main()
