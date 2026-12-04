#!/usr/bin/env python3
"""Freeze original BF16 attention-product semantics using independent PyTorch."""
import argparse
import hashlib
import json
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.output.exists() or args.output.resolve().is_relative_to(root):
        raise ValueError('output must be a new directory outside checkout')
    if torch.__version__ != '2.15.0':
        raise ValueError('independent reference requires pinned torch2.15.0')
    torch.set_num_threads(1)
    cases = []
    flat = lambda x: x.detach().float().reshape(-1).tolist()
    with torch.no_grad():
        # The first case preserves the observed M8/K8 midpoint failure. Each
        # head's first query has one visible nonzero probability; remaining
        # masked-key probabilities are exact zero, as in causal attention.
        for length, keys in ((1, 1), (3, 4), (8, 8)):
            for pattern in ('midpoint', 'mixed_sums'):
                heads, width = 2, 8
                probabilities = torch.zeros(heads, length, keys, dtype=torch.bfloat16)
                values = torch.zeros(heads, keys, width, dtype=torch.bfloat16)
                if pattern == 'midpoint':
                    for head in range(heads):
                        for query in range(length):
                            probabilities[head, query, query % keys] = .49609375 if query % 2 == 0 else .50390625
                        for key in range(keys):
                            values[head, key] = torch.tensor([-.375, .375, -.625, .625, -.875, .875, -.125, .125])
                else:
                    for head in range(heads):
                        for query in range(length):
                            visible = min(query + 1, keys)
                            for key in range(visible):
                                probabilities[head, query, key] = (key + head + 1) / 32
                        for key in range(keys):
                            for channel in range(width):
                                values[head, key, channel] = ((key * 5 + channel * 3 + head) % 19 - 9) / 16
                expected = probabilities @ values
                accumulated = (probabilities.float() @ values.float()).to(torch.bfloat16)
                # These dyadic fixtures have exact F32 products/sums. Establish
                # that the original BF16 matmul agrees before testing Rust.
                if not torch.equal(expected, accumulated):
                    raise ValueError('fixture does not independently establish BF16/F32-accumulate equivalence')
                cases.append(dict(name=f'{pattern}-M{length}-K{keys}',
                    probability_shape=list(probabilities.shape), value_shape=list(values.shape),
                    probabilities=flat(probabilities), values=flat(values),
                    expected_shape=list(expected.shape), expected=flat(expected)))
    first = cases[4]
    assert first['name'] == 'midpoint-M8-K8'
    assert first['expected'][0] == -.185546875
    args.output.mkdir(parents=True)
    fixture = args.output / 'inkling-original-attention-product.json'
    fixture.write_text(json.dumps(dict(cases=cases), indent=2) + '\n')
    provenance = dict(torch_version=torch.__version__, generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(), cases=len(cases),
        contract='Independent original eager attention BF16 probability/value matmul; Torch BF16 output equals independently computed F32 accumulation cast to BF16 for every fixture',
        midpoint=dict(probability=.49609375, value=-.375, product_f32=-.18603515625, expected_bf16=-.185546875),
        comparison='Exact BF16 values; no floating tolerance; positive/negative midpoint and nontrivial dyadic sum coverage',
        scope='Bounded attention-product regression; does not qualify full model or arbitrary matrix behavior')
    (args.output / 'inkling-original-attention-product-SOURCE.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(json.dumps(provenance))


if __name__ == '__main__':
    main()
