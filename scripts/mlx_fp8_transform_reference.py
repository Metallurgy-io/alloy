#!/usr/bin/env python3
"""Independent pinned FP8 transform capability and result fixtures."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.output.exists() or args.output.resolve().is_relative_to(root):
        parser.error('requires new external output directory')
    import mlx.core as mx
    assert mx.__version__ == '0.32.5'
    rows = ['# backend\top\tdtype\tmode\toutputs_or_ERROR']
    errors = []
    for backend, device in [('Cpu', mx.cpu), ('Gpu', mx.gpu)]:
        with mx.stream(mx.new_stream(device)):
            for dtype in ('float32', 'float16', 'bfloat16'):
                for op in ('encode', 'decode'):
                    function = (lambda x: mx.to_fp8(x)) if op == 'encode' else (lambda x: mx.from_fp8(x, dtype=getattr(mx, dtype)))
                    x = mx.array([0., -0., 1.0625, -1.1875, 448., -449.], dtype=getattr(mx, dtype)) if op == 'encode' else mx.array([0,128,56,185,126,255], dtype=mx.uint8)
                    x = x.reshape(2,3)
                    for mode in ('compile', 'vmap', 'jvp', 'vjp'):
                        try:
                            if mode == 'compile':
                                ys = [mx.compile(function)(x)]
                            elif mode == 'vmap':
                                ys = [mx.vmap(function)(x)]
                            elif mode == 'jvp':
                                a,b = mx.jvp(function, [x], [mx.ones_like(x)])
                                ys = [a,b]
                            else:
                                a,b = mx.vjp(function, [x], [mx.ones_like(function(x))])
                                ys = [a,*b]
                            mx.eval(*ys)
                            output = ';'.join(str(y.dtype).removeprefix('mlx.core.') + ':' + ','.join(repr(v) for v in y.astype(mx.float32).reshape(-1).tolist()) for y in ys)
                        except Exception as error:
                            output = 'ERROR'
                            errors.append({'backend':backend,'op':op,'dtype':dtype,'mode':mode,'error':str(error)})
                        rows.append('\t'.join([backend,op,dtype,mode,output]))
    data = ('\n'.join(rows)+'\n').encode()
    args.output.mkdir(parents=True)
    (args.output/'mlx0325-fp8-transforms.tsv').write_bytes(data)
    provenance = {'mlx_version':mx.__version__,'cases':len(rows)-1,'fixture_sha256':hashlib.sha256(data).hexdigest(),'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'errors':errors}
    (args.output/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(json.dumps(provenance))


if __name__ == '__main__':
    main()
