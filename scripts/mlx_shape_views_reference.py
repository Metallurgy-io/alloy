#!/usr/bin/env python3
"""Independent MLX0.32.5 shape/view and composition-transform reference."""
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
    rows=['# op\tdtype\tinput_shape\tinput\targument\toutputs_or_ERROR']
    def encode(x):return ':'.join([str(x.dtype).removeprefix('mlx.core.'),','.join(map(str,x.shape)) or '-',','.join(repr(float(v)) for v in x.reshape(-1).tolist()) or '-'])
    options={'expand_dims':['0','0,-1','empty','0,0','99'], 'squeeze':['none','empty','0','-1','0,0'],
        'flatten':['0,-1','-99,99','1,0'], 'moveaxis':['0,-1','0,0','99,0'],
        'swapaxes':['0,-1','0,0','99,0'], 'repeat':['2,none','2,-1','0,-1','-1,-1'],
        'tile':['empty','2','2,1','-1,1','0,1'], 'stack':['0','-1','99'],
        'split':['2,-1','0,-1','4,-1'], 'split_at':['empty','1','2,1','-1','99']}
    with mx.stream(mx.cpu):
        for dtype in (mx.float32,mx.float16,mx.bfloat16,mx.int32,mx.uint32,mx.bool_):
            for shape in [(2,3),(1,2,3,1),(),(0,3)]:
                count=1
                for n in shape:count*=n
                values=list(range(count));x=mx.array(values,dtype=dtype).reshape(shape)
                for op,arguments in options.items():
                    for argument in arguments:
                        axes=lambda:tuple(map(int,argument.split(','))) if argument!='empty' else ()
                        try:
                            if op=='expand_dims':result=mx.expand_dims(x,axes())
                            elif op=='squeeze':result=mx.squeeze(x,axis=None if argument=='none' else axes())
                            elif op in ('flatten','moveaxis','swapaxes'):result=getattr(mx,op)(x,*axes())
                            elif op=='repeat':
                                repeats,axis=argument.split(',');result=mx.repeat(x,int(repeats),axis=None if axis=='none' else int(axis))
                            elif op=='tile':result=mx.tile(x,axes())
                            elif op=='stack':result=mx.stack([x,x],axis=int(argument))
                            elif op=='split':
                                count,axis=axes();result=mx.split(x,count,axis=axis)
                            else:result=mx.split(x,axes(),axis=-1)
                            result=list(result) if isinstance(result,(list,tuple)) else [result];mx.eval(*result);out=';'.join(encode(y) for y in result)
                        except Exception:out='ERROR'
                        rows.append('\t'.join([op,str(dtype).removeprefix('mlx.core.'),','.join(map(str,shape)) or '-',','.join(map(str,values)) or '-',argument,out]))
        def pipeline(x):
            x=mx.expand_dims(x,0);x=mx.tile(x,(2,1,1));x=mx.moveaxis(x,0,2)
            parts=mx.split(x,2,axis=2);x=mx.stack([mx.squeeze(a,-1) for a in parts],axis=0)
            return mx.repeat(mx.flatten(x,0,1),2,axis=1)
        x=mx.arange(6,dtype=mx.float32).reshape(2,3)
        for mode in ('jvp','vjp'):
            y=pipeline(x);vectors=mx.ones_like(x if mode=='jvp' else y)
            result=getattr(mx,mode)(pipeline,[x],[vectors]);outputs=[*result[0],*result[1]];mx.eval(*outputs)
            rows.append('\t'.join([mode,'float32','2,3','0,1,2,3,4,5','pipeline',';'.join(encode(a) for a in outputs)]))
    args.output.mkdir(parents=True,exist_ok=True);path=args.output/'mlx0325-shape-views.tsv';path.write_text('\n'.join(rows)+'\n')
    meta={'mlx_version':mx.__version__,'reference_backend':'cpu','cases':len(rows)-1,'fixture_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'scope':'Selected shape/dtype/error and pipeline JVP/VJP contracts. Extensive transform, mixed-dtype stack, complex/F64 and unavailable backends remain open.'};(args.output/'provenance.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta))


if __name__=='__main__':main()
