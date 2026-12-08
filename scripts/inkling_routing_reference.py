#!/usr/bin/env python3
"""Pinned original-model routing reference with explicit low-index tie policy."""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path

import torch


class StableTopk:
    """Torch topk tie order is unspecified; upstream's kernel test requires low IDs."""
    def __getattr__(self, name):
        return getattr(torch, name)

    @staticmethod
    def topk(input, count, sorted=True):
        if not sorted:
            raise ValueError("reference expects sorted original routing")
        indices = torch.argsort(input, dim=-1, descending=True, stable=True)[..., :count]
        return input.gather(-1, indices), indices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.source_root / "source.json").read_text())
    if manifest["revision"] != "0c1634b03aa5c6976f098485b0da6050db7c4514":
        raise ValueError("incorrect original-model reference revision")
    name = "tests/models/inkling2/test_moe.py"
    source = args.source_root / name
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if source_sha != manifest["files"][name]:
        raise ValueError("reference source changed")
    module = ast.parse(source.read_text())
    function = next(node for node in module.body if isinstance(node, ast.FunctionDef)
                    and node.name == "_torch_select_experts")
    namespace = {"torch": StableTopk()}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    reference = namespace["_torch_select_experts"]
    torch.set_num_threads(1)
    scenarios = [
        ("ordinary", [-2., -.5, 0., 1., 2., -4., 8., 3.], [0.] * 8),
        ("biased", [-2., -.5, 0., 1., 2., -4., 8., 3.], [2., 0., 0., 0., 0., 3., -2., 0.]),
        ("ties", [0.] * 128, [0.] * 128),
        ("underflow", [-1000., -999., -1001., -998.], [0.] * 4),
        ("saturated", [100., 101., 102., 103.], [0.] * 4),
        ("wide", [math.sin(i * .17) * 5 for i in range(128)], [math.cos(i * .31) * .05 for i in range(128)]),
    ]
    lines = []
    for name, inputs, bias in scenarios:
        x = torch.tensor([inputs], dtype=torch.float32)
        b = torch.tensor(bias, dtype=torch.float32)
        for k in sorted({1, min(8, len(inputs)), len(inputs)}):
            for scale in (.125, 8.):
                weights, indices = reference(x, b, k, scale)
                fields = [f"{name}-{k}-{scale}", str(k), repr(scale)]
                fields.extend(",".join(map(repr, tensor.flatten().tolist()))
                              for tensor in (x, b, indices, weights))
                lines.append("\t".join(fields))
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "inkling-original-routing.tsv"
    path.write_text("# name\tk\tscale\tlogits\tbias\tindices\tweights\n" + "\n".join(lines) + "\n")
    provenance = {"repository": manifest["repository"], "revision": manifest["revision"],
                  "source": "tests/models/inkling2/test_moe.py::_torch_select_experts",
                  "source_sha256": source_sha, "cases": len(lines),
                  "tie_adapter": "Stable low-index topk, as required by pinned test_routing_matches_torch_and_breaks_ties_low; unchanged normalization body",
                  "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "fixture_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                  "scope": "CPU reference normalization and declared original tie policy; actual CUDA router/model remain unverified"}
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance))


if __name__ == "__main__":
    main()
