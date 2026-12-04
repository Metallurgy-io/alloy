#!/usr/bin/env python3
"""Generate independent MLX 0.32.5 reduction fixtures outside the checkout."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--operations', nargs='+', default=['all','any','sum','prod','min','max','mean','median','logsumexp'])
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.output.resolve().is_relative_to(root):
        parser.error('reference output must be outside the checkout')
    import mlx.core as mx
    if importlib.metadata.version('mlx') != '0.32.5' or mx.__version__ != '0.32.5':
        raise RuntimeError('reference requires MLX 0.32.5')
    policy = root/'vendor/mlx/python/tests/test_ops.py'
    if '("float16", 1e-3, 1e-3), ("float32", 1e-6, 1e-5)' not in policy.read_text():
        raise RuntimeError('review upstream dtype tolerances')
    def shape_text(shape):
        return ','.join(map(str,shape)) or '-'
    def values_text(values):
        return ','.join(str(int(v)) if isinstance(v,(bool,int)) else repr(float(v)) for v in values) or '-'
    rows=['# op\tdtype\tinput_shape\tinput_values\taxes\tkeepdims\toutput_dtype\toutput_shape\toutput_values']
    for operation in args.operations:
        for dtype in [mx.float32,mx.float16,mx.bfloat16,mx.int32,mx.uint32,mx.bool_]:
            values=[0,1,2,3,0,1,2,3,1,0,3,2]
            if dtype in [mx.float32,mx.float16,mx.bfloat16]:
                values=[v/4.-.5 for v in values]
            array=mx.array(values,dtype=dtype).reshape(2,2,3)
            for axes in [None,(),(-1,),(0,2),(1,0)]:
                for keepdims in [False,True]:
                    prefix=[operation,str(dtype).removeprefix('mlx.core.'),'2,2,3',values_text(values),'all' if axes is None else ','.join(map(str,axes)) or 'none',str(int(keepdims))]
                    try:
                        result=getattr(mx,operation)(array,axis=axes,keepdims=keepdims,stream=mx.cpu)
                        mx.eval(result)
                        rows.append('\t'.join(prefix+[str(result.dtype).removeprefix('mlx.core.'),shape_text(result.shape),values_text(result.reshape(-1).tolist())]))
                    except (ValueError,RuntimeError,IndexError) as error:
                        rows.append('\t'.join(prefix+['ERROR','-',str(error).replace('\t',' ').replace('\n',' ')]))
        for input_shape,values,axes in [
            ((),[2.],None),((),[2.],()),((),[2.],(-1,)),
            ((0,3),[],None),((0,3),[],(0,)),
            ((3,),[1.,float('nan'),2.],None),
            ((3,),[float('inf'),float('-inf'),1.],None)]:
            array=mx.array(values,dtype=mx.float32).reshape(input_shape)
            prefix=[operation,'float32',shape_text(input_shape),values_text(values),'all' if axes is None else ','.join(map(str,axes)) or 'none','0']
            try:
                result=getattr(mx,operation)(array,axis=axes,keepdims=False,stream=mx.cpu)
                mx.eval(result)
                rows.append('\t'.join(prefix+[str(result.dtype).removeprefix('mlx.core.'),shape_text(result.shape),values_text(result.reshape(-1).tolist())]))
            except (ValueError,RuntimeError,IndexError) as error:
                rows.append('\t'.join(prefix+['ERROR','-',str(error).replace('\t',' ').replace('\n',' ')]))
    args.output.mkdir(parents=True,exist_ok=True)
    path=args.output/'mlx0325-reductions.tsv'
    path.write_text('\n'.join(rows)+'\n')
    provenance={'version':mx.__version__,'backend':'cpu','cases':len(rows)-1,'operations':args.operations,'fixture_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'policy_sha256':hashlib.sha256(policy.read_bytes()).hexdigest(),'floating_policy':{'float32':{'atol':1e-6,'rtol':1e-5},'float16':{'atol':1e-3,'rtol':1e-3},'bfloat16':{'atol':1e-2,'rtol':1e-2}}}
    (args.output/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(json.dumps(provenance))


if __name__=='__main__':
    main()
