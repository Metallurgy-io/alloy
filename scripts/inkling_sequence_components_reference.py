#!/usr/bin/env python3
"""Independent sequence retrieval fixtures from the pinned original module."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path

import torch
from transformers.models.inkling2_loop import modeling_inkling2_loop as architecture
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic-reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.output.exists() or args.output.resolve().is_relative_to(root):
        raise ValueError("reference output must be a new directory outside checkout")
    source = Path(inspect.getfile(architecture))
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if source_sha != "6c2ea1859c77b8f255facaaa1ede45dc9d77ab4573a0fcc89c96f8b033eaddb5":
        raise ValueError("original architecture source changed")
    archived = json.loads((args.diagnostic_reference / "tiny_reference.json").read_text())
    torch.set_num_threads(1)
    rows = []
    csv = lambda value: ",".join(str(x) for x in value.reshape(-1).tolist())
    with torch.no_grad():
        for length in (1, 3, 8):
            for width in (4, 32):
                for block_count, query_count in ((0, 1), (2, 3), (5, 4)):
                    for dtype in (torch.float32, torch.bfloat16):
                        config = Inkling2LoopTextConfig.from_dict(archived["config"])
                        config.hidden_size = width
                        config._attn_implementation = "eager"
                        module = architecture.Inkling2LoopBlockAttentionResidual(config, query_count).eval()
                        queries = (torch.sin(torch.arange(query_count * width).float() * .11) * .2)
                        module.query.copy_(queries.reshape_as(module.query))
                        blocks = torch.sin(torch.arange(length * block_count * width).float() * .17)
                        blocks = blocks.reshape(1, length, block_count, width).to(dtype)
                        partial = torch.cos((torch.arange(length * width).float() + 5) * .07)
                        partial = partial.reshape(1, length, width).to(dtype)
                        expected = torch.stack(module(blocks, partial))
                        name = f"retrieval-{length}-{width}-{block_count}-{query_count}-{dtype}"
                        rows.append("\t".join((name, str(length), str(width), str(query_count),
                            str(block_count), str(dtype), csv(queries),
                            csv(blocks.permute(2, 0, 1, 3).float()), csv(partial.float()), csv(expected))))
    args.output.mkdir(parents=True)
    fixture = args.output / "inkling-sequence-retrieval.tsv"
    fixture.write_text("\n".join(rows) + "\n")
    # PyTorch's version-locked default float32 comparison tolerances.
    from torch.testing._comparison import default_tolerances
    rtol, atol = default_tolerances(torch.float32)
    provenance = {"architecture_sha256": source_sha, "torch_version": torch.__version__,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "fixture_sha256": hashlib.sha256(fixture.read_bytes()).hexdigest(),
        "cases": len(rows), "atol": atol, "rtol": rtol,
        "contract": "Unmodified original BlockAttentionResidual; independent sequence-axis module execution",
        "scope": "Synthetic component inputs; not trained-model or full sequence qualification"}
    (args.output / "inkling-sequence-retrieval-SOURCE.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance))


if __name__ == "__main__":
    main()
