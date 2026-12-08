#!/usr/bin/env python3
"""Independent version-locked shape/indexing conformance reference."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    if args.output.resolve().is_relative_to(root):parser.error('reference output must be outside checkout')
    import mlx.core as mx
    if importlib.metadata.version('mlx')!='0.32.5' or mx.__version__!='0.32.5':raise RuntimeError('reference requires MLX 0.32.5')
    rows=['# operation\tdtype\targument\toutput_dtype\toutput_shape\toutput_values']
    with mx.stream(mx.cpu):
        for dtype in [mx.float32,mx.float16,mx.bfloat16,mx.int32,mx.uint32,mx.bool_]:
            x=mx.array([[5,1,4],[0,3,2]],dtype=dtype)
            for axis in [None,0,1,-1]:
                indices=mx.array([-1,0],dtype=mx.int32)
                out=mx.take(x,indices,axis=axis)
                mx.eval(out)
                rows.append('\t'.join(['take',str(dtype).removeprefix('mlx.core.'),'none' if axis is None else str(axis),str(out.dtype).removeprefix('mlx.core.'),','.join(map(str,out.shape)),','.join(str(int(v)) if isinstance(v,(int,bool)) else repr(float(v)) for v in out.reshape(-1).tolist())]))
                if dtype!=mx.bool_:
                    out=mx.argsort(x,axis=axis)
                    mx.eval(out)
                    rows.append('\t'.join(['argsort',str(dtype).removeprefix('mlx.core.'),'none' if axis is None else str(axis),str(out.dtype).removeprefix('mlx.core.'),','.join(map(str,out.shape)),','.join(map(str,out.reshape(-1).tolist()))]))
            for shape in [(3,2),(-1,)]:
                out=mx.reshape(x,shape)
                mx.eval(out)
                rows.append('\t'.join(['reshape',str(dtype).removeprefix('mlx.core.'),','.join(map(str,shape)),str(out.dtype).removeprefix('mlx.core.'),','.join(map(str,out.shape)),','.join(str(int(v)) if isinstance(v,(int,bool)) else repr(float(v)) for v in out.reshape(-1).tolist())]))
            for operation in ['take_along_axis','slice','slice_update','select']:
                if operation=='take_along_axis':
                    out=mx.take_along_axis(x,mx.array([[-1,0],[1,0]],dtype=mx.int32),axis=1)
                elif operation=='slice':
                    out=x[:,::-1]
                elif operation=='slice_update':
                    out=mx.slice_update(x,mx.array([[8]],dtype=dtype),start_indices=mx.array([0,1],dtype=mx.int32),axes=(0,1))
                else:
                    out=mx.where(mx.array([[True,False,True]]),x,mx.array(-1.,dtype=mx.float32))
                mx.eval(out)
                rows.append('\t'.join([operation,str(dtype).removeprefix('mlx.core.'),'-',str(out.dtype).removeprefix('mlx.core.'),','.join(map(str,out.shape)),','.join(str(int(v)) if isinstance(v,(int,bool)) else repr(float(v)) for v in out.reshape(-1).tolist())]))
            for axis in [None,-1]:
                for reverse in [False,True]:
                    for inclusive in [False,True]:
                        for output_dtype in [None,mx.float32]:
                            out=mx.cumsum(x,axis=axis,reverse=reverse,inclusive=inclusive,dtype=output_dtype)
                            mx.eval(out)
                            argument=','.join(['none' if axis is None else str(axis),str(int(reverse)),str(int(inclusive)),'none' if output_dtype is None else 'float32'])
                            rows.append('\t'.join(['cumsum',str(dtype).removeprefix('mlx.core.'),argument,str(out.dtype).removeprefix('mlx.core.'),','.join(map(str,out.shape)),','.join(str(int(v)) if isinstance(v,(int,bool)) else repr(float(v)) for v in out.reshape(-1).tolist())]))
    args.output.mkdir(parents=True,exist_ok=True)
    path=args.output/'mlx0325-indexing.tsv';path.write_text('\n'.join(rows)+'\n')
    provenance={'version':mx.__version__,'backend':'cpu','cases':len(rows)-1,'comparison':'exact shape/dtype/integer or representable floating values','fixture_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.output/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n');print(json.dumps(provenance))


if __name__=='__main__':main()
