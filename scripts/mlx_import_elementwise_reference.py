#!/usr/bin/env python3
"""Independent MLX0.32.5 elementwise/view export/import conformance fixtures."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--family',choices=('all','slice','broadcast','reduction'),default='all')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.output.exists() or args.output.resolve().is_relative_to(root):
        parser.error('requires a new external output directory')
    import mlx.core as mx
    assert mx.__version__ == importlib.metadata.version('mlx') == '0.32.5'
    functions = {
        'Add':lambda x:x+2, 'Subtract':lambda x:x-2, 'Multiply':lambda x:x*2,
        'Divide':lambda x:x/2, 'Remainder':lambda x:mx.remainder(x,2),
        'Power':lambda x:mx.power(x,2), 'Maximum':lambda x:mx.maximum(x,2),
        'Minimum':lambda x:mx.minimum(x,2), 'LogAddExp':lambda x:mx.logaddexp(x,-float('inf')),
        'DivMod':lambda x:mx.divmod(x,2), 'Equal':lambda x:x==2,
        'NotEqual':lambda x:x!=2, 'Greater':lambda x:x>2, 'GreaterEqual':lambda x:x>=2,
        'Less':lambda x:x<2, 'LessEqual':lambda x:x<=2,
        'LogicalAnd':lambda x:mx.logical_and(x,mx.array([True,False,True,False])),
        'LogicalOr':lambda x:mx.logical_or(x,mx.array([True,False,True,False])),
        'Negative':lambda x:-x, 'Sign':lambda x:mx.sign(x),
        'Square':lambda x:mx.square(x), 'Copy':lambda x:mx.asarray(x,copy=True),
        'StopGradient':lambda x:mx.stop_gradient(x), 'Conjugate':lambda x:mx.conjugate(x),
        'ReshapeInfer':lambda x:x.reshape(-1,2),
        'ReshapeEmpty':lambda x:x[:0].reshape(0,2),
        'Transpose':lambda x:x.reshape(2,2).transpose(1,0),
        'TransposeNegative':lambda x:x.reshape(2,2).transpose(-1,-2),
        'AsTypeF16':lambda x:x.astype(mx.float16),
        'AsTypeBF16':lambda x:x.astype(mx.bfloat16),
        'AsTypeInt32':lambda x:x.astype(mx.int32),
        'SliceForward':lambda x:x[1:4:2],
        'SliceReverse':lambda x:x[::-1],
        'SliceEmpty':lambda x:x[2:2],
        'SliceSingleton':lambda x:x[1:2],
        'SliceClipped':lambda x:x[-99:99:2],
        'SliceNegativeStride':lambda x:x[3:0:-2],
        'Broadcast':lambda x:mx.broadcast_to(x.reshape(1,4),(3,4)),
        'BroadcastDynamic':lambda x:mx.broadcast_arrays(x.reshape(1,4),x.reshape(4,1))[0],
        'BroadcastAxes':lambda x:mx.matmul(x.reshape(1,2,2),mx.ones((3,2,2))),
        'BroadcastScalar':lambda x:mx.broadcast_to(x[0],(2,3)),
        'BroadcastEmpty':lambda x:mx.broadcast_to(x[:0].reshape(0,1),(0,3)),
        'SumKeep':lambda x:x.reshape(2,2).sum(axis=0,keepdims=True),
        'Sum':lambda x:x.sum(), 'Prod':lambda x:x.prod(),
        'Min':lambda x:x.min(), 'Max':lambda x:x.max(),
        'All':lambda x:mx.all(x), 'Any':lambda x:mx.any(x),
        'SumInt8':lambda x:x.astype(mx.int8).sum(),
        'SumBool':lambda x:x.astype(mx.bool_).sum(),
        'ProdU8':lambda x:x.astype(mx.uint8).prod(),
        'SumEmpty':lambda x:x[:0].sum(), 'ProdEmpty':lambda x:x[:0].prod(),
        'AllEmpty':lambda x:mx.all(x[:0]), 'AnyEmpty':lambda x:mx.any(x[:0]),
    }
    reductions = {'SumKeep','Sum','Prod','Min','Max','All','Any','SumInt8','SumBool','ProdU8','SumEmpty','ProdEmpty','AllEmpty','AnyEmpty'}
    if args.family != 'all':
        functions = {name:function for name,function in functions.items() if
                     (args.family == 'slice' and name.startswith('Slice')) or
                     (args.family == 'broadcast' and name.startswith('Broadcast')) or
                     (args.family == 'reduction' and name in reductions)}
    args.output.mkdir(parents=True)
    rows = []
    for backend, device in [('Cpu',mx.cpu),('Gpu',mx.gpu)]:
        if backend == 'Gpu' and not mx.metal.is_available():
            raise RuntimeError('Metal required')
        with mx.stream(mx.new_stream(device)):
            x = mx.array([1.,2.,3.,4.],dtype=mx.float32)
            for name, function in functions.items():
                path = args.output / f'{backend}-{name}.mlxfn'
                mx.export_function(str(path),function,x,shapeless=name in {'BroadcastDynamic','BroadcastAxes'})
                if name == 'BroadcastAxes' and b'BroadcastAxes' not in path.read_bytes():
                    raise AssertionError('fixture did not retain the intended BroadcastAxes primitive')
                ys = mx.import_function(str(path))(x)
                mx.eval(*ys)
                encoded = ';'.join(str(y.dtype).removeprefix('mlx.core.')+':'+
                                   (','.join(map(str,y.shape)) or '-')+':'+
                                   (','.join(repr(v) for v in y.astype(mx.float32).reshape(-1).tolist()) or '-') for y in ys)
                rows.append('\t'.join([path.name,encoded]))
    data = ('\n'.join(rows)+'\n').encode()
    (args.output/'outputs.tsv').write_bytes(data)
    (args.output/'provenance.json').write_text(json.dumps({'mlx_version':mx.__version__,'cases':len(rows),'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'outputs_sha256':hashlib.sha256(data).hexdigest(),'files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in args.output.glob('*.mlxfn')}},indent=2)+'\n')
    print(json.dumps({'cases':len(rows),'output':str(args.output)}))


if __name__ == '__main__':
    main()
