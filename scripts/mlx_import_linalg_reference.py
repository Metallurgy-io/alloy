#!/usr/bin/env python3
"""Generate independent MLX 0.32.5 CPU linear-algebra import fixtures."""
import argparse
import importlib.metadata
import json
import struct
from pathlib import Path
import mlx.core as mx


def words(arr):
    arr = mx.contiguous(arr)
    mx.eval(arr)
    raw = memoryview(arr).tobytes()
    if arr.dtype == mx.float32:
        return [f'{v:08x}' for (v,) in struct.iter_unpack('<I', raw)]
    if arr.dtype == mx.complex64:
        return [f'{re | (im << 32):016x}' for re, im in struct.iter_unpack('<II', raw)]
    raise ValueError(f'unsupported linalg fixture dtype {arr.dtype}')


def main():
    assert mx.__version__ == importlib.metadata.version('mlx') == '0.32.5'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    x_spd = mx.array([[4.0, 1.0], [1.0, 3.0]], dtype=mx.float32)
    x_rect = mx.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=mx.float32)
    x_tri = mx.array([[2.0, 0.0], [1.0, 4.0]], dtype=mx.float32)
    mx.eval(x_spd, x_rect, x_tri)

    cases = [
        ('cholesky_lower', lambda a: mx.linalg.cholesky(a, upper=False, stream=mx.cpu), x_spd),
        ('cholesky_upper', lambda a: mx.linalg.cholesky(a, upper=True, stream=mx.cpu), x_spd),
        ('inverse', lambda a: mx.linalg.inv(a, stream=mx.cpu), x_spd),
        ('tri_inverse', lambda a: mx.linalg.tri_inv(a, upper=False, stream=mx.cpu), x_tri),
        ('qrf', lambda a: mx.linalg.qr(a, stream=mx.cpu), x_rect),
        ('svd_vals', lambda a: mx.linalg.svd(a, compute_uv=False, stream=mx.cpu), x_rect),
        ('svd_uv', lambda a: mx.linalg.svd(a, compute_uv=True, stream=mx.cpu), x_rect),
        ('eigvals', lambda a: mx.linalg.eigvals(a, stream=mx.cpu), x_spd),
        ('eig', lambda a: mx.linalg.eig(a, stream=mx.cpu), x_spd),
        ('eigvalsh_l', lambda a: mx.linalg.eigvalsh(a, UPLO='L', stream=mx.cpu), x_spd),
        ('eigh_u', lambda a: mx.linalg.eigh(a, UPLO='U', stream=mx.cpu), x_spd),
    ]

    rows = []
    with mx.stream(mx.cpu):
        for name, fn, inp in cases:
            path = args.output / f'{name}.mlxfn'
            mx.export_function(str(path), fn, inp)
            outs = fn(inp)
            if not isinstance(outs, (list, tuple)):
                outs = [outs]
            in_shape = ','.join(map(str, inp.shape))
            in_words = ','.join(words(inp))
            out_specs = []
            for out in outs:
                out_shape = ','.join(map(str, out.shape)) or '-'
                out_words = ','.join(words(out)) or '-'
                dtype_id = {mx.float32: 10, mx.complex64: 13}[out.dtype]
                out_specs.append(f'{dtype_id}:{out_shape}:{out_words}')
            rows.append('\t'.join([path.name, in_shape, in_words, ';'.join(out_specs)]))

    (args.output / 'outputs.tsv').write_text('\n'.join(rows) + '\n')
    print(json.dumps({'cases': len(rows), 'output': str(args.output)}))


if __name__ == '__main__':
    main()
