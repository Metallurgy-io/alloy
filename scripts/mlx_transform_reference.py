#!/usr/bin/env python3
"""Independent MLX 0.32.5 multi-input/output autodiff fixture generator."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.output.resolve().is_relative_to(root):
        parser.error('reference output must be outside the checkout')
    import mlx.core as mx
    if importlib.metadata.version('mlx') != '0.32.5' or mx.__version__ != '0.32.5':
        raise RuntimeError('reference requires MLX 0.32.5')
    rows = ['# mode\tinput_dtype\tpart\tindex\toutput_dtype\tshape\tvalues']
    for dtype in [mx.float32, mx.float16, mx.bfloat16]:
        with mx.stream(mx.cpu):
            x = mx.array([[.5,1.],[-.5,2.]],dtype=dtype)
            y = mx.array([2.,-1.],dtype=dtype)
            dx = mx.array([[.25,.5],[-1.,2.]],dtype=dtype)
            dy = mx.array([1.,-.5],dtype=dtype)
            cotangents = [mx.array([[1.,-2.],[.5,3.]],dtype=dtype),mx.array([[0.,1.],[2.,-1.]],dtype=dtype)]
            def function(x,y):
                return [x*y+mx.sin(x),x+y]
            for mode, result in [('jvp',mx.jvp(function,[x,y],[dx,dy])),('vjp',mx.vjp(function,[x,y],cotangents))]:
                for part, arrays in zip(['values','derivatives'],result):
                    for index,out in enumerate(arrays):
                        mx.eval(out)
                        rows.append('\t'.join([mode,str(dtype).removeprefix('mlx.core.'),part,str(index),str(out.dtype).removeprefix('mlx.core.'),','.join(map(str,out.shape)) or '-',','.join(map(repr,out.reshape(-1).tolist())) or '-']))
    args.output.mkdir(parents=True,exist_ok=True)
    gradients=['# dtype\targnums\tvalues\tgradients']
    with mx.stream(mx.cpu):
        for dtype in [mx.float32,mx.float16,mx.bfloat16]:
            x,y=mx.array(.5,dtype=dtype),mx.array(2.,dtype=dtype)
            def loss(x,y):
                return x*x*y+mx.sin(x),x+y
            for indices in [[0],[1],[1,0]]:
                values,derivatives=mx.value_and_grad(loss,argnums=indices)(x,y)
                mx.eval(values,derivatives)
                derivatives=list(derivatives) if isinstance(derivatives,tuple) else [derivatives]
                gradients.append('\t'.join([str(dtype).removeprefix('mlx.core.'),','.join(map(str,indices)),','.join(map(repr,[v.item() for v in values])),','.join(map(repr,[v.item() for v in derivatives]))]))
    gradient_path=args.output/'mlx0325-value-grad.tsv'
    gradient_path.write_text('\n'.join(gradients)+'\n')
    mapped=['# dtype\tmode\tindex\tshape\tvalues']
    with mx.stream(mx.cpu):
        for dtype in [mx.float32,mx.float16,mx.bfloat16]:
            x=mx.array([[.5,1.,-.5],[2.,0.,1.5]],dtype=dtype)
            for mode in ['mapped','unmapped','default']:
                y=mx.array([2.,-1.],dtype=dtype) if mode=='unmapped' else mx.array([[2.,1.,0.],[0.,1.,2.]],dtype=dtype)
                kwargs={'in_axes':(1,None),'out_axes':[1,0]} if mode=='unmapped' else {}
                if mode=='mapped':kwargs={'in_axes':(0,0),'out_axes':[0,0]}
                outputs=mx.vmap(function,**kwargs)(x,y)
                for index,out in enumerate(outputs):
                    mx.eval(out)
                    mapped.append('\t'.join([str(dtype).removeprefix('mlx.core.'),mode,str(index),','.join(map(str,out.shape)),','.join(map(repr,out.reshape(-1).tolist()))]))
    mapped_path=args.output/'mlx0325-vmap.tsv'
    mapped_path.write_text('\n'.join(mapped)+'\n')
    path=args.output/'mlx0325-transforms.tsv'
    path.write_text('\n'.join(rows)+'\n')
    provenance={'version':mx.__version__,'backend':'cpu','cases':len(rows)-1,'fixture_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'floating_policy':{'float32':{'atol':1e-6,'rtol':1e-5},'float16':{'atol':1e-3,'rtol':1e-3},'bfloat16':{'atol':1e-2,'rtol':1e-2}}}
    provenance['gradient_sha256']=hashlib.sha256(gradient_path.read_bytes()).hexdigest()
    provenance['vmap_sha256']=hashlib.sha256(mapped_path.read_bytes()).hexdigest()
    (args.output/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(json.dumps(provenance))


if __name__=='__main__':
    main()
