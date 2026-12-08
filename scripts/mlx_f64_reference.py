#!/usr/bin/env python3
"""Pinned operation-level F64 CPU/Metal capability and numerical reference."""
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
    rows=['# backend\top\toutput_or_ERROR\tdiagnostic']
    def encode(x):
        # Observation is an explicit CPU copy after the target operation has
        # evaluated. Do not classify a later GPU flatten/copy as an error in
        # a metadata-only transpose which already succeeded.
        with mx.stream(mx.cpu):
            return ':'.join([str(x.dtype).removeprefix('mlx.core.'),','.join(map(str,x.shape)) or '-',','.join(repr(float(v)) for v in x.reshape(-1).tolist()) or '-'])
    with mx.stream(mx.cpu):
        a=mx.array([1.+2.**-52,2.,3.,4.+2.**-50],dtype=mx.float64).reshape(2,2)
        b=mx.array([2.,.5,1.,2.],dtype=mx.float64).reshape(2,2);mx.eval(a,b)
    operations=['abs','negative','sin','exp','log','sqrt','add','multiply','divide','matmul','sum','mean','logsumexp','cumsum','cumprod','var','std','det','inv','qr','eigh','svd','transpose','reshape','arange','linspace']
    for backend in ('cpu','gpu'):
        if backend=='gpu' and not mx.metal.is_available():continue
        with mx.stream(getattr(mx,backend)):
            for op in operations:
                try:
                    if op in ('add','multiply','divide','matmul'):result=getattr(mx,op)(a,b)
                    elif op in ('sum','mean','logsumexp','cumsum','cumprod','var','std'):result=getattr(mx,op)(a,axis=-1)
                    elif op in ('det','inv','qr','eigh','svd'):result=getattr(mx.linalg,op)(a)
                    elif op=='reshape':result=mx.reshape(a,(4,))
                    elif op=='arange':result=mx.arange(0.,1.,.25,dtype=mx.float64)
                    elif op=='linspace':result=mx.linspace(0.,1.,5,dtype=mx.float64)
                    else:result=getattr(mx,op)(a)
                    outputs=list(result) if isinstance(result,(tuple,list)) else [result];mx.eval(*outputs);output=';'.join(encode(x) for x in outputs);diagnostic='-'
                except Exception as error:output='ERROR';diagnostic=str(error).replace('\n',' ').replace('\t',' ')
                rows.append('\t'.join([backend,op,output,diagnostic]))
    args.output.mkdir(parents=True,exist_ok=True);path=args.output/'mlx0325-f64.tsv';path.write_text('\n'.join(rows)+'\n')
    meta={'mlx_version':mx.__version__,'cases':len(rows)-1,'fixture_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'scope':'26selected F64 operation contracts per available CPU/Metal backend; explicit refusals and native no-op/view behavior. Not blanket backend or full F64 qualification.','tolerance':{'absolute':2e-14,'relative':2e-13}};(args.output/'provenance.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta))


if __name__=='__main__':main()
