#!/usr/bin/env python3
"""Independent pinned MLX0.32.5 linear algebra contract fixtures."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error('reference output must be outside checkout')
    import mlx.core as mx
    if mx.__version__ != '0.32.5' or importlib.metadata.version('mlx') != '0.32.5':
        raise RuntimeError('requires pinned MLX0.32.5')
    operations = ['cholesky_lower', 'cholesky_upper', 'cholesky_inv', 'tri_inv',
                  'inv', 'pinv', 'det', 'eig', 'eigvals', 'eigh', 'eigvalsh',
                  'lu', 'lu_factor', 'qr', 'slogdet', 'solve', 'solve_triangular',
                  'svd', 'svd_values', 'cross', 'norm', 'norm_empty', 'norm_numeric',
                  'norm_frobenius', 'norm_nuclear']
    rows = ['# backend\top\tdtype\tshape\tinput\toutputs_or_ERROR\tdiagnostic']
    def numbers(values):
        return ','.join(repr(float(v)) for v in values) or '-'
    def encode(a):
        return ':'.join([str(a.dtype).removeprefix('mlx.core.'),
                         ','.join(map(str, a.shape)) or '-',
                         numbers(mx.real(a).reshape(-1).tolist()),
                         numbers(mx.imag(a).reshape(-1).tolist())])
    for backend in ['cpu', 'gpu']:
        if backend == 'gpu' and not mx.metal.is_available():
            continue
        with mx.stream(getattr(mx, backend)):
            for dtype in [mx.float32, mx.float16, mx.bfloat16, mx.int32]:
                for shape in [(2,2), (2,2,2), (3,)]:
                    values = [4.,2.,2.,5.] * (2 if len(shape) == 3 else 1) if len(shape) > 1 else [1.,2.,3.]
                    a = mx.array(values, dtype=dtype).reshape(shape)
                    for op in operations:
                        try:
                            if op.startswith('norm'):
                                options = {'axis': ()} if op == 'norm_empty' else {}
                                if op == 'norm_numeric': options['ord'] = 2.
                                if op == 'norm_frobenius': options['ord'] = 'fro'
                                if op == 'norm_nuclear': options['ord'] = 'nuc'
                                result = mx.linalg.norm(a, **options)
                            elif op == 'cross': result = mx.linalg.cross(a, a, axis=-1)
                            elif op == 'cholesky_upper': result = mx.linalg.cholesky(a, upper=True)
                            elif op == 'cholesky_lower': result = mx.linalg.cholesky(a, upper=False)
                            elif op == 'solve': result = mx.linalg.solve(a, a)
                            elif op == 'solve_triangular': result = mx.linalg.solve_triangular(a, a, upper=False)
                            elif op == 'svd_values': result = mx.linalg.svd(a, compute_uv=False)
                            else: result = getattr(mx.linalg, op)(a)
                            result = list(result) if isinstance(result, (tuple,list)) else [result]
                            mx.eval(*result)
                            output, error = ';'.join(encode(a) for a in result), '-'
                        except Exception as exception:
                            output, error = 'ERROR', str(exception).replace('\t',' ').replace('\n',' ')
                        rows.append('\t'.join([backend,op,str(dtype).removeprefix('mlx.core.'),
                            ','.join(map(str,shape)),numbers(values),output,error]))
    args.output.mkdir(parents=True,exist_ok=True)
    path = args.output / 'mlx0325-linalg.tsv'
    path.write_text('\n'.join(rows)+'\n')
    provenance = {'mlx_version':mx.__version__,'cases':len(rows)-1,
        'fixture_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope':'Selected F32/F16/BF16/I32 native backend, error, shape, multi-result and numeric contracts. Complex inputs, transforms and exhaustive shapes remain open.'}
    (args.output/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(json.dumps(provenance))


if __name__ == '__main__':
    main()
