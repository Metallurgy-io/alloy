#!/usr/bin/env python3
"""Generate independent MLX 0.32.5 fast and quantized import fixtures."""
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
    if arr.dtype in (mx.float32, mx.uint32, mx.int32):
        return [f'{v:08x}' for (v,) in struct.iter_unpack('<I', raw)]
    raise ValueError(f'unsupported fixture dtype {arr.dtype}')


def main():
    assert mx.__version__ == importlib.metadata.version('mlx') == '0.32.5'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    with mx.stream(mx.gpu):
        x = mx.arange(64, dtype=mx.float32).reshape(2, 32) / 16.0
        w_norm = mx.ones((32,), dtype=mx.float32)
        b_norm = mx.zeros((32,), dtype=mx.float32)
        qkv = mx.arange(128, dtype=mx.float32).reshape(1, 2, 2, 32) / 64.0
        w_mat = mx.arange(4 * 32, dtype=mx.float32).reshape(4, 32) / 32.0
        wq, scales, biases = mx.quantize(w_mat, group_size=32, bits=4, mode='affine')
        w_experts = mx.stack([w_mat, w_mat * 0.5], axis=0)
        wq_exp, s_exp, b_exp = mx.quantize(w_experts, group_size=32, bits=4, mode='affine')
        idx = mx.array([1, 0], dtype=mx.uint32)
        a_bmm = mx.ones((32, 32), dtype=mx.float32)
        b_bmm = mx.ones((32, 32), dtype=mx.float32) * 0.5
        mx.eval(x, w_norm, b_norm, qkv, w_mat, wq, scales, biases, w_experts, wq_exp, s_exp, b_exp, idx, a_bmm, b_bmm)

        cases = [
            ('rmsnorm', lambda t: mx.fast.rms_norm(t, w_norm, 1e-5), x),
            ('layernorm', lambda t: mx.fast.layer_norm(t, w_norm, b_norm, 1e-5), x),
            ('rope', lambda t: mx.fast.rope(t, dims=16, traditional=False, base=10000.0, scale=1.0, offset=0), qkv),
            ('sdpa', lambda t: mx.fast.scaled_dot_product_attention(t, t, t, scale=0.25, mask='causal'), qkv),
            ('quantize', lambda t: mx.quantize(t, group_size=32, bits=4, mode='affine'), x),
            ('qmm', lambda t: mx.quantized_matmul(t, wq, scales, biases, transpose=True, group_size=32, bits=4, mode='affine'), x),
            ('gathermm', lambda t: mx.gather_mm(t, w_experts.swapaxes(-1, -2), lhs_indices=idx, rhs_indices=idx), x),
            ('gatherqmm', lambda t: mx.gather_qmm(t, wq_exp, s_exp, b_exp, lhs_indices=idx, rhs_indices=idx, transpose=True, group_size=32, bits=4, mode='affine'), x),
            ('blockmm', lambda t: mx.block_masked_mm(t, b_bmm, block_size=32), a_bmm),
        ]

        rows = []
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
                dtype_id = {mx.uint32: 3, mx.float32: 10}[out.dtype]
                out_shape = ','.join(map(str, out.shape)) or '-'
                out_words = ','.join(words(out)) or '-'
                out_specs.append(f'{dtype_id}:{out_shape}:{out_words}')
            rows.append('\t'.join([path.name, in_shape, in_words, ';'.join(out_specs)]))

    (args.output / 'outputs.tsv').write_text('\n'.join(rows) + '\n')
    print(json.dumps({'cases': len(rows), 'output': str(args.output)}))


if __name__ == '__main__':
    main()
