#!/usr/bin/env python3
"""Sequence convolution/state fixtures from unchanged original Inkling modules."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path

import torch
from transformers.cache_utils import DynamicCache
from transformers.models.inkling2_loop import modeling_inkling2_loop as architecture
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic-reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("reference output must be a new directory outside checkout")
    source = Path(inspect.getfile(architecture))
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if source_sha != "6c2ea1859c77b8f255facaaa1ede45dc9d77ab4573a0fcc89c96f8b033eaddb5":
        raise ValueError("original architecture source changed")
    archived = json.loads((args.diagnostic_reference / "tiny_reference.json").read_text())
    torch.set_num_threads(1)
    cases = []
    flat = lambda value: value.detach().float().reshape(-1).tolist()
    with torch.no_grad():
        for dynamic in (False, True):
            for length in (1, 3, 8):
                for kernel in (1, 3):
                    for width in (8, 32):
                        for prefix in ((0,) if kernel == 1 else (0, kernel - 1)):
                            for dtype in (torch.float32, torch.bfloat16):
                                heads = (2 if width == 8 else 4) if dynamic else 1
                                source_width = 8
                                config = Inkling2LoopTextConfig.from_dict(archived["config"])
                                cache = DynamicCache(config=config)
                                history = torch.sin(torch.arange(prefix * width).float() * .13).reshape(prefix, width)
                                if prefix:
                                    cache.update_conv_state(history.T.unsqueeze(0), 0, state_idx=0,
                                                            conv_kernel_size=kernel)
                                if dynamic:
                                    module = architecture.Inkling2LoopDynamicShortConvolution(
                                        width, source_width, heads, kernel, 0, 0).eval()
                                    module.weight_proj.to(dtype=dtype)
                                    module.weight_proj.weight.copy_(torch.cos(
                                        torch.arange(heads * kernel * source_width).float() * .19
                                    ).reshape(heads * kernel, source_width) * .1)
                                    module.static_weight.copy_(torch.sin(
                                        torch.arange(kernel * width).float() * .23).reshape(kernel, width) * .2)
                                    taps = module.static_weight
                                    projection = flat(module.weight_proj.weight)
                                else:
                                    module = architecture.Inkling2LoopShortConvolution(width, kernel, 0, 0).eval()
                                    module.conv1d.weight.copy_(torch.cos(
                                        torch.arange(width * kernel).float() * .23).reshape(width, 1, kernel) * .2)
                                    taps = module.conv1d.weight.squeeze(1).T
                                    projection = []
                                x = torch.sin((torch.arange(length * width).float() + 2) * .07)
                                x = x.reshape(1, length, width).to(dtype)
                                src = torch.cos((torch.arange(length * source_width).float() + 3) * .09)
                                src = src.reshape(1, length, source_width).to(dtype)
                                output = module(x, dynamic_input=src, cache=cache).bfloat16()
                                def state():
                                    raw = cache.get_conv_state(0, state_idx=0)
                                    return raw[..., -(kernel - 1):].transpose(1, 2) if kernel > 1 else raw[..., :0].transpose(1, 2)
                                expected_state = flat(state())
                                probe = torch.cos((torch.arange(2 * width).float() + 7) * .11)
                                probe = probe.reshape(1, 2, width).to(dtype)
                                probe_src = torch.sin((torch.arange(2 * source_width).float() + 11) * .17)
                                probe_src = probe_src.reshape(1, 2, source_width).to(dtype)
                                continuation = module(probe, dynamic_input=probe_src, cache=cache).bfloat16()
                                cases.append({"name": f"conv-{dynamic}-{length}-{kernel}-{width}-{prefix}-{dtype}",
                                    "dynamic": dynamic, "length": length, "kernel": kernel, "width": width,
                                    "heads": heads, "source_width": source_width, "dtype": str(dtype),
                                    "history": flat(history), "taps": flat(taps), "projection": projection,
                                    "input": flat(x), "source": flat(src), "output": flat(output),
                                    "state": expected_state, "probe": flat(probe), "probe_source": flat(probe_src),
                                    "continuation": flat(continuation), "continuation_state": flat(state())})
    args.output.mkdir(parents=True)
    fixture = args.output / "inkling-sequence-convolution.json"
    fixture.write_text(json.dumps({"cases": cases}, indent=2, allow_nan=False) + "\n")
    from torch.testing._comparison import default_tolerances
    rtol, atol = default_tolerances(torch.bfloat16)
    provenance = {"architecture_sha256": source_sha, "torch_version": torch.__version__,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "fixture_sha256": hashlib.sha256(fixture.read_bytes()).hexdigest(), "cases": len(cases),
        "atol": atol, "rtol": rtol, "state_comparison": "exact copied F32 values",
        "contract": "Original static/dynamic short-convolution modules and DynamicCache;explicit BF16 output cast",
        "scope": "Synthetic components;not trained-model or complete sequence qualification"}
    (args.output / "inkling-sequence-convolution-SOURCE.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance))


if __name__ == "__main__":
    main()
