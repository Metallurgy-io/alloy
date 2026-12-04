#!/usr/bin/env python3
"""Freeze sequence message-gate outputs from the unchanged pinned original module."""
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
    parser.add_argument('--diagnostic-reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.output.exists() or args.output.resolve().is_relative_to(root):
        raise ValueError('output must be a new directory outside checkout')
    source_sha = hashlib.sha256(Path(inspect.getfile(architecture)).read_bytes()).hexdigest()
    if source_sha != '6c2ea1859c77b8f255facaaa1ede45dc9d77ab4573a0fcc89c96f8b033eaddb5':
        raise ValueError('original architecture source changed')
    archived = json.loads((args.diagnostic_reference / 'tiny_reference.json').read_text())
    torch.set_num_threads(1)
    cases = []
    flat = lambda x: x.detach().float().reshape(-1).tolist()
    with torch.no_grad():
        for length in (1, 3, 8):
            for width, rank in ((4, 2), (32, 8)):
                for dtype in (torch.float32, torch.bfloat16):
                    config = Inkling2LoopTextConfig.from_dict(archived['config'])
                    config.hidden_size = width
                    config.loop_gate_rank = rank
                    module = architecture.Inkling2LoopMessageGate(config).eval()
                    for number, parameter in enumerate(module.parameters()):
                        values = torch.sin((torch.arange(parameter.numel()).float() + number * 7) * .13) * .15
                        parameter.copy_(values.reshape_as(parameter))
                    module.down_proj.to(dtype=dtype)
                    x = torch.sin((torch.arange(length * width).float() + 3) * .17).reshape(1, length, width).to(dtype)
                    message = torch.cos((torch.arange(length * width).float() + 11) * .07).reshape_as(x).to(dtype)
                    expected = module(x, message)
                    cases.append(dict(length=length, width=width, rank=rank,
                        dtype=str(dtype), eps=config.rms_norm_eps, input=flat(x), message=flat(message),
                        down=flat(module.down_proj.weight), forget=flat(module.forget_gate_proj.weight),
                        gain=flat(module.message_gate_proj.weight), expected=flat(expected)))
    args.output.mkdir(parents=True)
    fixture = args.output / 'inkling-sequence-message-gate.json'
    fixture.write_text(json.dumps(dict(cases=cases), indent=2) + '\n')
    from torch.testing._comparison import default_tolerances
    rtol, atol = default_tolerances(torch.float32)
    # BF16 down projection is checked at the original input dtype tolerance.
    bf16_rtol, bf16_atol = default_tolerances(torch.bfloat16)
    provenance = dict(architecture_sha256=source_sha, torch_version=torch.__version__,
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(), cases=len(cases),
        f32_atol=atol, f32_rtol=rtol, bf16_atol=bf16_atol, bf16_rtol=bf16_rtol,
        contract='Unchanged original MessageGate sequence execution; F32 output; down projection uses configured F32/BF16 weight dtype',
        scope='Synthetic independent component reference, not trained checkpoint qualification')
    (args.output / 'inkling-sequence-message-gate-SOURCE.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(json.dumps(provenance))


if __name__ == '__main__':
    main()
