#!/usr/bin/env python3
"""Independent pinned MLX serialization capabilities and Rust-export readback."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rust-exports', type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.output.exists() or args.output.resolve().is_relative_to(root):
        parser.error('requires a new output directory outside checkout')
    import mlx.core as mx
    assert mx.__version__ == importlib.metadata.version('mlx') == '0.32.5'
    args.output.mkdir(parents=True)
    records = []
    for name, device in [('Cpu', mx.cpu), ('Gpu', mx.gpu)]:
        if name == 'Gpu' and not mx.metal.is_available():
            raise RuntimeError('Metal required')
        with mx.stream(mx.new_stream(device)):
            for op in ('encode', 'decode', 'add'):
                x = mx.array([0,128,56,126], dtype=mx.uint8) if op == 'decode' else mx.array([0.,-0.,1.0625,448.])
                function = {'encode':lambda a:mx.to_fp8(a), 'decode':lambda a:mx.from_fp8(a,dtype=mx.float32), 'add':lambda a:a+a}[op]
                path = args.output / f'{name}-{op}.mlxfn'
                try:
                    mx.export_function(str(path), function, x)
                except Exception as error:
                    expected = 'ToFP8' if op == 'encode' else 'FromFP8'
                    if op == 'add' or f'Unable to serialize primitive {expected}' not in str(error):
                        raise
                    records.append({'backend':name,'op':op,'status':'unsupported','error':str(error)})
                else:
                    if op != 'add':
                        raise AssertionError('upstream serialization capability changed')
                    actual = mx.import_function(str(path))(x)[0].tolist()
                    assert actual == [0.,-0.,2.125,896.]
                    records.append({'backend':name,'op':op,'status':'roundtrip','values':actual})
            if args.rust_exports:
                function = mx.import_function(str(args.rust_exports / f'{name}-multiple.mlxfn'))
                for width in (2,4):
                    actual = function(mx.array([2.]*width))[0].tolist()
                    assert actual == [2.5]*width
                    records.append({'backend':name,'source':'rust','width':width,'values':actual})
                for x in (mx.array([1.]*3),mx.array([1,2],dtype=mx.int32)):
                    try:
                        function(x)
                    except ValueError as error:
                        assert 'No imported function found' in str(error)
                    else:
                        raise AssertionError('invalid signature accepted')
    result = {'mlx_version':mx.__version__,'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'records':records}
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'records':len(records),'output':str(args.output)}))


if __name__ == '__main__':
    main()
