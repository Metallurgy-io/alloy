#!/usr/bin/env python3
"""Freeze independent MLX 0.32.5 E4M3 conversion results before Rust execution."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.output.exists() or args.output.resolve().is_relative_to(root):
        parser.error('output must be a new directory outside checkout')
    import mlx.core as mx
    assert mx.__version__ == importlib.metadata.version('mlx') == '0.32.5'
    rows = ['# backend\tdtype\tdecoded_f32\treencoded_bytes']
    extended = ['# backend\top\tdtype\tshape\tview\tinput\toutput_or_ERROR']
    for backend, device in [('Cpu', mx.cpu), ('Gpu', mx.gpu)]:
        if backend == 'Gpu' and not mx.metal.is_available():
            raise RuntimeError('Metal required')
        with mx.stream(mx.new_stream(device)):
            for dtype in ('float32', 'float16', 'bfloat16') + (('float64',) if backend == 'Cpu' else ()):
                decoded = mx.from_fp8(mx.array(list(range(256)), dtype=mx.uint8), dtype=getattr(mx, dtype))
                encoded = mx.to_fp8(decoded)
                mx.eval(decoded, encoded)
                rows.append('\t'.join([backend, dtype,
                    ','.join(repr(v) for v in decoded.astype(mx.float32).tolist()),
                    ','.join(map(str, encoded.tolist()))]))
            positive = mx.from_fp8(mx.array(list(range(127)), dtype=mx.uint8)).tolist()
            boundaries = [0., -0., float('inf'), -float('inf'), float('nan'), 1e5, -1e5]
            for lo, hi in zip(positive, positive[1:]):
                midpoint = (lo + hi) / 2
                delta = (hi - lo) / 1024
                for value in (midpoint - delta, midpoint, midpoint + delta):
                    boundaries.extend([value, -value])
            for dtype in ('float32', 'float16', 'bfloat16', 'float64'):
                cases = [('encode', (len(boundaries),), 'identity', boundaries),
                         ('encode', (), 'identity', [-0.]),
                         ('encode', (0, 3), 'identity', []),
                         ('encode', (2, 3), 'transpose', [1.0625, 1.1875, 448., -449., float('inf'), -0.]),
                         ('decode', (), 'identity', [128]),
                         ('decode', (0, 3), 'identity', []),
                         ('decode', (2, 3), 'transpose', [0, 128, 126, 127, 254, 255])]
                if dtype == 'float64':
                    cases.append(('encode', (4,), 'identity', [1.0625 - 2**-30, 1.0625, 1.0625 + 2**-30, -(1.0625 + 2**-30)]))
                for op, shape, view, values in cases:
                    try:
                        x = mx.array(values, dtype=mx.uint8 if op == 'decode' else getattr(mx, dtype)).reshape(shape)
                        if view == 'transpose':
                            x = x.T
                        y = mx.from_fp8(x, dtype=getattr(mx, dtype)) if op == 'decode' else mx.to_fp8(x)
                        mx.eval(y)
                        output = ','.join(repr(v) for v in y.reshape(-1).tolist()) or '-'
                    except Exception:
                        output = 'ERROR'
                    extended.append('\t'.join([backend, op, dtype, ','.join(map(str, shape)) or '-', view,
                                                ','.join(repr(v) for v in values) or '-', output]))
    data = ('\n'.join(rows) + '\n').encode()
    args.output.mkdir(parents=True)
    (args.output / 'mlx0325-fp8.tsv').write_bytes(data)
    extra = ('\n'.join(extended) + '\n').encode()
    (args.output / 'mlx0325-fp8-boundaries.tsv').write_bytes(extra)
    provenance = {
        'mlx_version': mx.__version__, 'cases': len(rows) - 1, 'codes_per_case': 256,
        'comparison': 'exact finite values, signed zero, NaN classification and output bytes',
        'fixture_sha256': hashlib.sha256(data).hexdigest(),
        'boundary_fixture_sha256': hashlib.sha256(extra).hexdigest(),
        'boundary_cases': len(extended) - 1,
        'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'native_source_sha256': hashlib.sha256((root / 'vendor/mlx/mlx/ops.cpp').read_bytes()).hexdigest(),
    }
    (args.output / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(json.dumps(provenance))


if __name__ == '__main__':
    main()
