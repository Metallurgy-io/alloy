#!/usr/bin/env python3
"""Independent MLX0.32.5 fast normalization dtype/backend/transform fixtures."""
import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.output.exists() or args.output.resolve().is_relative_to(root):
        parser.error('output must be a new directory outside checkout')
    import mlx.core as mx
    if mx.__version__ != '0.32.5' or importlib.metadata.version('mlx') != '0.32.5':
        raise RuntimeError('requires pinned distribution/native MLX0.32.5')
    dtypes = {name: getattr(mx, name) for name in ('float32', 'float16', 'bfloat16', 'int32', 'uint32', 'bool_', 'complex64')}

    def number(v):
        return 'NaN' if math.isnan(v) else repr(float(v))

    def encode(a):
        return ':'.join([str(a.dtype).removeprefix('mlx.core.'), ','.join(map(str, a.shape)) or '-',
                         ','.join(number(v) for v in a.astype(mx.float32).reshape(-1).tolist()) or '-'])

    def spec(dtype, shape, values, view='identity'):
        return ':'.join([dtype, ','.join(map(str, shape)) or '-', ','.join(map(str, values)) or '-', view])

    def array(text):
        dtype, shape, values, view = text.split(':')
        shape = () if shape == '-' else tuple(map(int, shape.split(',')))
        values = [] if values == '-' else list(map(float, values.split(',')))
        if dtype == 'complex64':
            values = [complex(v, .5) for v in values]
        a = mx.array(values, dtype=dtypes[dtype]).reshape(shape)
        return a.T if view == 'transpose' else a

    rows = ['# backend\tmode\top\tx\tweight\tbias\tepsilon\toutputs_or_ERROR']
    for backend, device in [('Cpu', mx.cpu), ('Gpu', mx.gpu)]:
        if backend == 'Gpu' and not mx.metal.is_available():
            raise RuntimeError('Metal required for this fixture batch')
        with mx.stream(mx.new_stream(device)):
            for dtype in dtypes:
                for shape, view in [((4,), 'identity'), ((2, 4), 'identity'), ((2, 1, 4), 'identity'),
                                    ((2, 3), 'transpose'), ((), 'identity'), ((0, 4), 'identity'), ((2, 0), 'identity')]:
                    values = [((i * 7) % 19 - 8) / 4 for i in range(math.prod(shape))]
                    xspec = spec(dtype, shape, values, view)
                    width = shape[0] if view == 'transpose' else shape[-1] if shape else 4
                    params = ['-'] + [spec(kind, (width,), [1 + i / 8 for i in range(width)])
                                     for kind in ('float32', 'float16', 'bfloat16', 'int32')]
                    params += [spec('float32', (width + 1,), [1.] * (width + 1)),
                               spec('float32', (1, width), [1.] * width)]
                    for op in ('rms', 'layer'):
                        combinations = [(weight, '-') for weight in params]
                        if op == 'layer':
                            combinations += [('-', bias) for bias in params[1:]]
                            combinations += [(weight, spec('float32', (width,), [.125] * width)) for weight in params[1:5]]
                        for weight, bias in combinations:
                            eps = 1e-5
                            try:
                                x = array(xspec)
                                w = None if weight == '-' else array(weight)
                                b = None if bias == '-' else array(bias)
                                result = mx.fast.rms_norm(x, w, eps) if op == 'rms' else mx.fast.layer_norm(x, w, b, eps)
                                mx.eval(result)
                                output = encode(result)
                            except Exception:
                                output = 'ERROR'
                            rows.append('\t'.join([backend, 'eval', op, xspec, weight, bias, repr(eps), output]))
            for op in ('rms', 'layer'):
                for eps in (0., -1., float('nan'), float('inf')):
                    xspec = spec('float32', (2, 4), [0., 1., 2., 3., 0., 0., 0., 0.])
                    try:
                        x = array(xspec)
                        y = mx.fast.rms_norm(x, None, eps) if op == 'rms' else mx.fast.layer_norm(x, None, None, eps)
                        mx.eval(y)
                        output = encode(y)
                    except Exception:
                        output = 'ERROR'
                    rows.append('\t'.join([backend, 'eval', op, xspec, '-', '-', repr(eps), output]))
                for weighted in (False, True):
                    xspec = spec('float32', (2, 4), [-2., 1., 3., .5, 4., -.5, 2., 1.])
                    wspec = spec('float32', (4,), [1., .5, -1., 2.]) if weighted else '-'
                    bspec = spec('float32', (4,), [.25, -.5, 1., 0.]) if weighted and op == 'layer' else '-'
                    x, w, b = array(xspec), None if wspec == '-' else array(wspec), None if bspec == '-' else array(bspec)
                    def function(a):
                        return mx.fast.rms_norm(a, w, 1e-5) if op == 'rms' else mx.fast.layer_norm(a, w, b, 1e-5)
                    for mode in ('jvp', 'vjp'):
                        try:
                            result = getattr(mx, mode)(function, [x], [mx.ones_like(x)])
                            outputs = [*result[0], *result[1]]
                            mx.eval(*outputs)
                            output = ';'.join(encode(a) for a in outputs)
                        except Exception:
                            output = 'ERROR'
                        rows.append('\t'.join([backend, mode, op, xspec, wspec, bspec, '1e-5', output]))
    args.output.mkdir(parents=True)
    fixture = args.output / 'mlx0325-normalization.tsv'
    fixture.write_text('\n'.join(rows) + '\n')
    source = root / 'vendor/mlx/python/tests/test_fast.py'
    provenance = dict(mlx_version='0.32.5', cases=len(rows)-1,
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),
        tolerance_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        tolerances={'rms': {'float32': 1e-6, 'float16': 1e-3, 'bfloat16': 1e-2},
                    'layer': {'float32': 1e-5, 'float16': 5e-3, 'bfloat16': 5e-2}},
        scope='Backend-matched public normalization, dtype promotion, optional affine terms, strided/empty/rank/parameter errors, epsilon behavior and selected F32 input JVP/VJP; F64 and affine-parameter derivatives remain open')
    (args.output / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(json.dumps(provenance))


if __name__ == '__main__':
    main()
