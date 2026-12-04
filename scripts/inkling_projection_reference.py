#!/usr/bin/env python3
"""Generate original packed-weight/projection fixtures from pinned references.

Weight decoding executes unchanged upstream test_moe.py helpers. Activations
come from independently generated NVFP4/MXFP8 fixtures, not candidate code.
Projection uses the upstream reference's FP64 contraction then BF16 output.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import struct

import torch


def numbers(field):
    return [float(value) for value in field.split(",")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--activation-fixtures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.source_root / "source.json").read_text())
    if manifest["revision"] != "0c1634b03aa5c6976f098485b0da6050db7c4514":
        raise ValueError("incorrect original-model reference revision")
    source_name = "tests/models/inkling2/test_moe.py"
    source = args.source_root / source_name
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if source_sha != manifest["files"][source_name]:
        raise ValueError("original decode reference hash mismatch")
    module = ast.parse(source.read_text())
    definitions = [node for node in module.body if (
        isinstance(node, ast.FunctionDef) and node.name in {"dequant_nvfp4", "dequant_mxfp8"}
    ) or (isinstance(node, ast.Assign) and any(
        isinstance(target, ast.Name) and target.id == "E2M1" for target in node.targets))]
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(source), "exec"), namespace)
    torch.set_num_threads(1)
    lines = []
    activation_hashes = {}
    for fmt in ("nvfp4", "mxfp8"):
        fixture = args.activation_fixtures / f"inkling-original-{fmt}-activation.tsv"
        activation_hashes[fixture.name] = hashlib.sha256(fixture.read_bytes()).hexdigest()
        known = {row[0]: row for line in fixture.read_text().splitlines()
                 if not line.startswith("#") and (row := line.split("\t"))}
        for k, n in [(32, 4), (64, 8), (64, 32)]:
            for dtype_name in ("float32", "bfloat16"):
                if fmt == "nvfp4":
                    names = [f"levels-{k}--3-{dtype_name}", f"mixed-{k}-{dtype_name}",
                             f"outlier-{k}-{dtype_name}", f"levels-{k}-7-{dtype_name}"]
                    decoded_field = 7
                else:
                    names = [f"levels-{k}--1-{dtype_name}", f"levels-{k}-7-{dtype_name}",
                             f"scale-boundary-{k}-449.0-{dtype_name}",
                             f"scale-boundary-{k}-896.0-{dtype_name}"]
                    decoded_field = 6
                x = torch.tensor([numbers(known[name][2]) for name in names])
                activation = torch.tensor([numbers(known[name][decoded_field]) for name in names])
                experts = 3
                order = [2, 0, 2, 1]
                if fmt == "nvfp4":
                    codes = [(i * 7 + i // 17) % 16 for i in range(experts * n * k)]
                    raw = bytes(codes[i] | codes[i + 1] << 4 for i in range(0, len(codes), 2))
                    scales = torch.tensor([([0, 40, 48, 56, 64, 72][i % 6])
                        for i in range(experts * n * k // 16)], dtype=torch.uint8).reshape(experts, n, k // 16)
                    packed = torch.tensor(list(raw), dtype=torch.uint8).reshape(experts, n, k // 2)
                    amax = torch.tensor([.5, 1.25, 2.])
                    denominator = torch.tensor(3.)
                    decoded = namespace["dequant_nvfp4"](packed, scales.view(torch.float8_e4m3fn)).double()
                    decoded *= (amax / denominator).double()[:, None, None]
                else:
                    values = [0, 1, 7, 8, 24, 40, 56, 64, 72, 100, 126,
                              128, 129, 135, 136, 168, 184, 192, 200, 228, 254]
                    raw = bytes(values[(i * 7 + i // 17) % len(values)]
                                for i in range(experts * n * k))
                    scales = torch.tensor([120 + i % 11 for i in range(experts * n * k // 32)],
                                          dtype=torch.uint8).reshape(experts, n, k // 32)
                    packed = torch.tensor(list(raw), dtype=torch.uint8).reshape(experts, n, k)
                    decoded = namespace["dequant_mxfp8"](packed.view(torch.float8_e4m3fn), scales).double()
                    amax, denominator = torch.tensor([]), torch.tensor(1.)
                selected = decoded[order]
                projected = torch.einsum("rk,rnk->rn", activation.double(), selected).bfloat16().float()
                words = list(struct.unpack("<" + "I" * (len(raw) // 4), raw))
                fields = [f"{fmt}-{k}-{n}-{dtype_name}", fmt, dtype_name, str(k), str(n)]
                fields.extend(",".join(map(repr, value)) for value in [
                    x.flatten().tolist(), words, scales.flatten().tolist(),
                    amax.tolist(), [denominator.item()], order,
                    decoded.float().flatten().tolist(), projected.flatten().tolist()])
                lines.append("\t".join(fields))
    args.output.mkdir(parents=True, exist_ok=True)
    fixture = args.output / "inkling-original-projection.tsv"
    fixture.write_text("# name\tformat\tdtype\tk\tn\tinputs\tpacked_u32\tscales\tamax\tdenominator\torder\tdecoded_weights\tprojection_bf16\n"
                       + "\n".join(lines) + "\n")
    provenance = {"repository": manifest["repository"], "revision": manifest["revision"],
                  "decode_source": source_name, "decode_source_sha256": source_sha,
                  "activation_fixture_sha256": activation_hashes,
                  "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "fixture_sha256": hashlib.sha256(fixture.read_bytes()).hexdigest(),
                  "torch_version": torch.__version__, "cases": len(lines),
                  "projection_tolerance": {"atol_times_max_abs": 1e-3, "rtol": 1e-2,
                    "source": "Pinned test_moe.py::test_bmm_matches_dequantized_matmul, fixed before candidate comparison"},
                  "scope": "Synthetic original-format logical packed decoding and selected-expert projections; not actual checkpoint payload or full-model qualification"}
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance))


if __name__ == "__main__":
    main()
