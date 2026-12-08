#!/usr/bin/env python3
"""Pinned diagonal/trace/triangular reference,excluding unsafe native offsets."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parents[1]):p.error('output must be outside checkout')
    import mlx.core as mx
    if mx.__version__!='0.32.5' or importlib.metadata.version('mlx')!='0.32.5':raise RuntimeError('requires MLX0.32.5')
    rows=['# backend\top\tinput\targument\toutputs_or_ERROR']
    def nums(values):return ','.join(repr(float(v)) for v in values) or '-'
    def encode(x):
        with mx.stream(mx.cpu):return ':'.join([str(x.dtype).removeprefix('mlx.core.'),','.join(map(str,x.shape)) or '-',nums(mx.real(x).reshape(-1).tolist()),nums(mx.imag(x).reshape(-1).tolist())])
    for backend in ('cpu','gpu'):
        if backend=='gpu' and not mx.metal.is_available():continue
        with mx.stream(getattr(mx,backend)):
            for dtype in (mx.float32,mx.float16,mx.bfloat16,mx.int32,mx.uint32,mx.bool_,mx.complex64):
                for shape in ((),(3,),(0,),(2,3),(2,2,3),(0,3)):
                    n=1
                    for d in shape:n*=d
                    values=[complex(i+1,i%3-1) if dtype==mx.complex64 else i+1 for i in range(n)];a=mx.array(values,dtype=dtype).reshape(shape)
                    for offset in (-2,0,1,99):
                        cases=[('diag',str(offset)),('tril',str(offset)),('triu',str(offset))]
                        for axis1,axis2 in ((0,1),(-2,-1),(1,1),(99,0)):
                            cases.append(('diagonal',f'{offset},{axis1},{axis2}'))
                            cases += [('trace',f'{offset},{axis1},{axis2},{cast}') for cast in ('none','float32')]
                        for op,arg in cases:
                            try:
                                if op in ('diag','tril','triu'):result=getattr(mx,op)(a,k=offset)
                                elif op=='diagonal':
                                    off,first,second=map(int,arg.split(','));result=mx.diagonal(a,offset=off,axis1=first,axis2=second)
                                else:
                                    off,first,second,cast=arg.split(',');result=mx.trace(a,offset=int(off),axis1=int(first),axis2=int(second),**({} if cast=='none' else {'dtype':mx.float32}))
                                mx.eval(result);out=encode(result)
                            except Exception:out='ERROR'
                            rows.append('\t'.join([backend,op,encode(a),arg,out]))
                dummy=mx.array(0.,dtype=dtype)
                for dimensions in ((2,3),(0,3),(-1,3),(3,-1)):
                    for offset in (-2,0,1,99):
                        try:result=mx.tri(*dimensions,k=offset,dtype=dtype);mx.eval(result);out=encode(result)
                        except Exception:out='ERROR'
                        rows.append('\t'.join([backend,'tri',encode(dummy),','.join(map(str,(*dimensions,offset))),out]))
            def function(x):return mx.sum(mx.tril(x))+mx.trace(x)+mx.sum(mx.diagonal(x,offset=1))+mx.sum(mx.diag(mx.diagonal(x),k=1))
            x=mx.arange(1,7,dtype=mx.float32).reshape(2,3)
            for mode in ('jvp','vjp'):
                try:result=getattr(mx,mode)(function,[x],[mx.ones_like(x if mode=='jvp' else function(x))]);outputs=[*result[0],*result[1]];mx.eval(*outputs);out=';'.join(encode(a) for a in outputs)
                except Exception:out='ERROR'
                rows.append('\t'.join([backend,mode,encode(x),'-',out]))
    args.output.mkdir(parents=True,exist_ok=True);path=args.output/'mlx0325-diagonal.tsv';path.write_text('\n'.join(rows)+'\n');meta={'mlx_version':mx.__version__,'reference_backends':['cpu','metal'],'cases':len(rows)-1,'fixture_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'scope':'Selected dtype,offset,axis,empty and composed JVP/VJP contracts. Unsafe signed offset/width boundaries tested only through Rust guards. F64 and broader transforms/backend qualification remain open.'};(args.output/'provenance.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta))


if __name__=='__main__':main()
