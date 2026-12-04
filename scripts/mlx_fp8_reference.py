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
    for backend, device in [('Cpu', mx.cpu), ('Gpu', mx.gpu)]:
        if backend == 'Gpu' and not mx.metal.is_available():
            raise RuntimeError('Metal required')
        with mx.stream(mx.new_stream(device)):
            for dtype in ('float32', 'float16', 'bfloat16'):
                decoded = mx.from_fp8(mx.array(list(range(256)), dtype=mx.uint8), dtype=getattr(mx, dtype))
                encoded = mx.to_fp8(decoded)
                mx.eval(decoded, encoded)
                rows.append('\t'.join([backend, dtype,
                    ','.join(repr(v) for v in decoded.astype(mx.float32).tolist()),
                    ','.join(map(str, encoded.tolist()))]))
    data = ('\n'.join(rows) + '\n').encode()
    args.output.mkdir(parents=True)
    (args.output / 'mlx0325-fp8.tsv').write_bytes(data)
    provenance = {
        'mlx_version': mx.__version__, 'cases': 6, 'codes_per_case': 256,
        'comparison': 'exact finite values, signed zero, NaN classification and output bytes',
        'fixture_sha256': hashlib.sha256(data).hexdigest(),
        'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'native_source_sha256': hashlib.sha256((root / 'vendor/mlx/mlx/ops.cpp').read_bytes()).hexdigest(),
    }
    (args.output / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(json.dumps(provenance))


if __name__ == '__main__':
    main()
