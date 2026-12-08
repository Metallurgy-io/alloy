#!/usr/bin/env python3
"""Pinned MLX0.32.5 variance/std numerical, dtype and derivative reference."""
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
    rows=['# op\tdtype\tshape\treal\timag\taxes\tkeepdims\tddof\toutputs_or_ERROR']
    def encode(a):return ':'.join([str(a.dtype).removeprefix('mlx.core.'),','.join(map(str,a.shape)) or '-',','.join(repr(float(v)) for v in a.reshape(-1).tolist()) or '-'])
    with mx.stream(mx.cpu):
        for dtype in (mx.float32,mx.float16,mx.bfloat16,mx.int32,mx.uint32,mx.bool_,mx.complex64):
            for shape,real in [((2,3),[1,4,2,5,3,6]),((),[2]),((0,3),[])]:
                imag=[(i%3)-1 for i in range(len(real))] if dtype==mx.complex64 else []
                values=[complex(r,i) for r,i in zip(real,imag)] if dtype==mx.complex64 else real
                a=mx.array(values,dtype=dtype).reshape(shape)
                for op in ('var','std'):
                    for axes in ('all','empty','0','-1','0,1','1,1','99'):
                        axis=None if axes=='all' else (() if axes=='empty' else tuple(map(int,axes.split(','))))
                        for keep in (False,True):
                            for ddof in (-1,0,1,6):
                                try:
                                    result=getattr(mx,op)(a,axis=axis,keepdims=keep,ddof=ddof);mx.eval(result);out=encode(result)
                                except Exception:out='ERROR'
                                rows.append('\t'.join([op,str(dtype).removeprefix('mlx.core.'),','.join(map(str,shape)) or '-',','.join(map(str,real)) or '-',','.join(map(str,imag)) or '-',axes,str(int(keep)),str(ddof),out]))
        for op in ('var','std'):
            for ddof in (0,1):
                a=mx.array([1.,4.,2.,5.,3.,6.]).reshape(2,3)
                def function(x):return getattr(mx,op)(x,axis=-1,ddof=ddof)
                for mode in ('jvp','vjp'):
                    try:
                        result=getattr(mx,mode)(function,[a],[mx.ones_like(a if mode=='jvp' else function(a))]);outputs=[*result[0],*result[1]];mx.eval(*outputs);out=';'.join(encode(x) for x in outputs)
                    except Exception:out='ERROR'
                    rows.append('\t'.join([mode+'_'+op,'float32','2,3','1,4,2,5,3,6','-','-1','0',str(ddof),out]))
    args.output.mkdir(parents=True,exist_ok=True);path=args.output/'mlx0325-statistics.tsv';path.write_text('\n'.join(rows)+'\n')
    meta={'mlx_version':mx.__version__,'reference_backend':'cpu','cases':len(rows)-1,'fixture_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'scope':'Selected real/complex variance/std,ddof,empty/axes/keepdims and F32JVP/VJP. F64,special-value inputs and exhaustive transformations remain open.'};(args.output/'provenance.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta))


if __name__=='__main__':main()
