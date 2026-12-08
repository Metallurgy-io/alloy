#!/usr/bin/env python3
"""Pinned MLX0.32.5 array creation reference, independent of Rust bindings."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error('output must be outside checkout')
    import mlx.core as mx
    if mx.__version__!='0.32.5' or importlib.metadata.version('mlx')!='0.32.5':
        raise RuntimeError('requires MLX0.32.5')
    rows=['# op\tdtype\targuments\toutput_dtype\toutput_shape\tvalues_or_error']
    def record(op,dtype,arg):
        dims=lambda:tuple(map(int,arg.split(','))) if arg!='-' else ()
        try:
            if op in ('zeros','ones'): result=getattr(mx,op)(dims(),dtype=dtype)
            elif op=='full': result=mx.full(dims(),mx.array([1.,2.,3.]),dtype=dtype)
            elif op=='full_like':result=mx.full_like(mx.array([[0.,0.,0.],[0.,0.,0.]],dtype=mx.float16),mx.array([1.,2.,3.]),dtype=dtype)
            elif op in ('zeros_like','ones_like'):
                a=mx.array([[0.,1.,2.],[3.,4.,5.]],dtype=mx.float16)
                result=getattr(mx,op)(a,**({} if arg=='preserve' else {'dtype':dtype}))
            elif op=='arange':result=mx.arange(*map(float,arg.split(',')),dtype=dtype)
            elif op=='linspace':
                start,stop,count,endpoint=arg.split(',')
                result=mx.linspace(float(start),float(stop),int(count),endpoint=bool(int(endpoint)),dtype=dtype)
            elif op=='eye': result=mx.eye(*dims()[:2],k=dims()[2],dtype=dtype)
            elif op=='identity':result=mx.identity(int(arg),dtype=dtype)
            else:raise ValueError(op)
            mx.eval(result)
            result_fields=[str(result.dtype).removeprefix('mlx.core.'),','.join(map(str,result.shape)) or '-',','.join(repr(float(v)) for v in result.reshape(-1).tolist()) or '-']
        except Exception as error:
            result_fields=['ERROR','-',str(error).replace('\n',' ').replace('\t',' ')]
        rows.append('\t'.join([op,str(dtype).removeprefix('mlx.core.'),arg,*result_fields]))
    with mx.stream(mx.cpu):
        for dtype in (mx.float32,mx.float16,mx.bfloat16,mx.int32,mx.uint32,mx.bool_):
            for op in ('zeros','ones','full'):
                for shape in ('-','2,3','0,3','-1,3'):record(op,dtype,shape)
            record('full_like',dtype,'-')
            for op in ('zeros_like','ones_like'):
                for mode in ('preserve','explicit'):record(op,dtype,mode)
            for args_ in ('0,5,1','5,0,-2','2,0,1','0,1,0.2','0,1,0','nan,2,1','0,2,inf'):record('arange',dtype,args_)
            for count in (-1,0,1,5):
                for endpoint in (0,1):record('linspace',dtype,f'-1,2,{count},{endpoint}')
            for dims_ in ('2,3,0','3,2,1','3,2,-1','0,3,0','2,3,99','-1,3,0'):record('eye',dtype,dims_)
            for size in ('0','3','-1'):record('identity',dtype,size)
    args.output.mkdir(parents=True,exist_ok=True)
    path=args.output/'mlx0325-creation.tsv';path.write_text('\n'.join(rows)+'\n')
    provenance={'mlx_version':mx.__version__,'reference_backend':'cpu','cases':len(rows)-1,'fixture_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'scope':'Selected scalar/empty/broadcast/dtype/range/endpoint native creation semantics. Complex/F64, transforms and exhaustive limits remain open.'}
    (args.output/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n');print(json.dumps(provenance))


if __name__=='__main__':main()
