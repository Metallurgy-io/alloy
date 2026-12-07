#!/usr/bin/env python3
"""Pinned View graphs, independently evaluated as raw words by MLX 0.32.5."""
import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path
sys.dont_write_bytecode = True
from mlx_import_generator_reference import graph, spec, SIZES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error('requires a new external output directory')
    import mlx.core as mx
    assert mx.__version__ == '0.32.5' and mx.metal.is_available()
    args.output.mkdir(parents=True)
    rows = []
    for backend, device in [('Cpu', mx.cpu), ('Gpu', mx.gpu)]:
        with mx.stream(mx.new_stream(device)):
            for dtype in range(14):
                if backend == "Gpu" and dtype == 11:
                    continue  # MLX rejects float64 GPU metadata during import.
                # Non-Boolean words include NaN payload, sign bit and low bits.
                values = [0x01000100, 0x00010001, 0, 1] if dtype == 0 else [0x7fa12345, 0x80000000, 0x3f800001, 0xffffffff]
                shape = [16 // SIZES[dtype]]
                path = args.output / f'{backend}-View{dtype}.mlxfn'
                path.write_bytes(graph(backend, 'View', spec([], dtype)[-5:], shape, dtype, [4]))
                source = mx.array(values, dtype=mx.uint32)
                result = mx.import_function(str(path))(source)[0]
                oracle = source.view(getattr(mx, ['bool_', 'uint8', 'uint16', 'uint32', 'uint64', 'int8', 'int16', 'int32', 'int64', 'float16', 'float32', 'float64', 'bfloat16', 'complex64'][dtype]))
                mx.eval(result, oracle)
                unsigned = {1:mx.uint8, 2:mx.uint16, 4:mx.uint32, 8:mx.uint64}[SIZES[dtype]]
                # Read on CPU without numerical conversion, preserving NaNs and wide integers.
                with mx.stream(mx.cpu):
                    expected = result.view(unsigned).tolist()
                    assert expected == oracle.view(unsigned).tolist(), path.name
                rows.append('\t'.join([path.name,str(dtype),','.join(map(str,shape)),'4',','.join(f'{v:x}' for v in values),','.join(f'{v:x}' for v in expected)]))
            for dtype in [7, 10]:
                path = args.output / f'{backend}-Scalar{dtype}.mlxfn'
                path.write_bytes(graph(backend,'View',spec([],dtype)[-5:],[],dtype,[]))
                source = mx.array(0x7fa12345,dtype=mx.uint32)
                result = mx.import_function(str(path))(source)[0]
                mx.eval(result)
                with mx.stream(mx.cpu):
                    expected = result.view(mx.uint32).item()
                assert expected == 0x7fa12345
                rows.append('\t'.join([path.name,str(dtype),'-','-','7fa12345',f'{expected:x}']))
    data = '\n'.join(rows)+'\n'
    (args.output/'outputs.tsv').write_text(data)
    (args.output/'provenance.json').write_text(json.dumps({'mlx_version':mx.__version__,'cases':len(rows),'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'outputs_sha256':hashlib.sha256(data.encode()).hexdigest(),'files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in args.output.glob('*.mlxfn')}},indent=2)+'\n')
    print(json.dumps({'cases':len(rows),'output':str(args.output)}))


if __name__ == '__main__':
    main()
