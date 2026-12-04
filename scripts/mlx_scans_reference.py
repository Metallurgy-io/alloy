#!/usr/bin/env python3
"""Pinned independent MLX scan values, dtypes, axes and derivatives."""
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
    rows=['# op\tdtype\tshape\tinput\taxis\treverse\tinclusive\tcast\toutput_or_ERROR']
    def encode(a):return ':'.join([str(a.dtype).removeprefix('mlx.core.'),','.join(map(str,a.shape)) or '-',','.join(repr(float(v)) for v in a.reshape(-1).tolist()) or '-'])
    with mx.stream(mx.cpu):
        for dtype in (mx.float32,mx.float16,mx.bfloat16,mx.int32,mx.uint32,mx.bool_):
            for shape,values in [((2,3),[2,0,3,1,4,2]),((),[2]),((0,3),[])]:
                a=mx.array(values,dtype=dtype).reshape(shape)
                for op in ('cumsum','cumprod','cummax','cummin'):
                    for axis in (None,0,-1,99):
                        for reverse in (False,True):
                            for inclusive in (False,True):
                                for cast in ((None,mx.float32) if op in ('cumsum','cumprod') else (None,)):
                                    try:
                                        kw={'axis':axis,'reverse':reverse,'inclusive':inclusive}
                                        if cast is not None:kw['dtype']=cast
                                        result=getattr(mx,op)(a,**kw);mx.eval(result);out=encode(result)
                                    except Exception:out='ERROR'
                                    rows.append('\t'.join([op,str(dtype).removeprefix('mlx.core.'),','.join(map(str,shape)) or '-',','.join(map(str,values)) or '-',str(axis).lower(),str(int(reverse)),str(int(inclusive)),'none' if cast is None else 'float32',out]))
        def pipeline(a):return mx.cumsum(mx.cumprod(a,axis=-1,reverse=True,inclusive=False),axis=0,inclusive=True)
        for values in ([1.,2.,3.,4.,5.,6.],[1.,0.,3.,0.,5.,6.]):
            a=mx.array(values).reshape(2,3)
            for mode in ('jvp','vjp','jvp_sum','vjp_sum','jvp_min','vjp_min','jvp_max','vjp_max'):
                function=(lambda x:mx.cumsum(x,axis=-1,reverse=True,inclusive=False)) if mode.endswith('_sum') else pipeline
                if mode.endswith('_min'):function=lambda x:mx.cummin(x,axis=-1,reverse=True,inclusive=False)
                if mode.endswith('_max'):function=lambda x:mx.cummax(x,axis=-1,reverse=True,inclusive=False)
                try:
                    result=getattr(mx,mode.split('_')[0])(function,[a],[mx.ones_like(a)]);outputs=[*result[0],*result[1]];mx.eval(*outputs);out=';'.join(encode(x) for x in outputs)
                except Exception:out='ERROR'
                rows.append('\t'.join([mode,'float32','2,3',','.join(map(str,values)),'pipeline','0','1','none',out]))
    args.output.mkdir(parents=True,exist_ok=True);path=args.output/'mlx0325-scans.tsv';path.write_text('\n'.join(rows)+'\n')
    meta={'mlx_version':mx.__version__,'reference_backend':'cpu','cases':len(rows)-1,'fixture_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'scope':'Selected numeric/dtype/axis/empty scan contracts and sum-product JVP/VJP including zeros. Complex/F64, special values and exhaustive transforms remain open.'};(args.output/'provenance.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta))


if __name__=='__main__':main()
