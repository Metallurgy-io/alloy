#!/usr/bin/env python3
"""Generate exact explicit-key fixtures with the independent MLX 0.32.5 wheel."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.output.resolve().is_relative_to(root):
        parser.error("reference artifacts must be outside the checkout")
    upstream = root / "vendor/mlx/python/tests/test_ops.py"
    blas = root / "vendor/mlx/python/tests/test_blas.py"
    if '("float16", 1e-3, 1e-3), ("float32", 1e-6, 1e-5)' not in upstream.read_text() or '(mx.bfloat16, 1e-2)' not in blas.read_text():
        raise RuntimeError("review the pinned upstream dtype tolerance policy")
    import mlx.core as mx
    if importlib.metadata.version("mlx") != "0.32.5" or mx.__version__ != "0.32.5":
        raise RuntimeError("reference requires MLX 0.32.5")
    rows = ["# seed\tkey\tsplit2\tsplit5"]
    for seed in [0, 1, 42, 2**32 + 7, 2**64 - 1]:
        key = mx.random.key(seed)
        two = mx.random.split(key, 2, stream=mx.cpu)
        five = mx.random.split(key, 5, stream=mx.cpu)
        mx.eval(key, two, five)
        rows.append("\t".join([str(seed), *[",".join(map(str, a.reshape(-1).tolist())) for a in (key, two, five)]]))
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "mlx0325-random.tsv"
    path.write_text("\n".join(rows) + "\n")
    categorical = ["# seed\tdtype\taxis\tmode\targument\toutput_shape\toutput_values"]
    for seed in [0, 1, 42, 2**32 + 7, 2**64 - 1]:
        for dtype in [mx.float32, mx.float16, mx.bfloat16]:
            logits = mx.array([[1., 0., -1.], [0., 2., -2.]], dtype=dtype)
            for axis in [-1, 0]:
                for mode in ["default", "samples", "shape"]:
                    arg = {"default": "-", "samples": "4", "shape": "4,2" if axis == -1 else "4,3"}[mode]
                    kwargs = {"axis": axis, "key": mx.random.key(seed), "stream": mx.cpu}
                    if mode == "samples":
                        kwargs["num_samples"] = 4
                    if mode == "shape":
                        kwargs["shape"] = tuple(map(int, arg.split(',')))
                    result = mx.random.categorical(logits, **kwargs)
                    mx.eval(result)
                    assert result.dtype == mx.uint32
                    categorical.append("\t".join([str(seed), str(dtype).removeprefix("mlx.core."), str(axis), mode, arg, ",".join(map(str,result.shape)) or "-", ",".join(map(str,result.reshape(-1).tolist()))]))
    categorical_path = args.output / "mlx0325-categorical.tsv"
    categorical_path.write_text("\n".join(categorical) + "\n")
    # Freeze the same upstream dtype tolerance policy as the numerical fixture
    # suite, before the Rust distribution implementations are compared.
    distributions = ["# operation\tseed\tdtype\tshape\toutput_dtype\toutput_shape\tvalues"]
    for seed in [0, 42, 2**64 - 1]:
        for shape in [(), (2, 3), (0, 3)]:
            for dtype in [mx.float32, mx.float16, mx.bfloat16]:
                for operation in ["uniform", "normal", "normal_broadcast", "gumbel", "laplace", "truncated_normal"]:
                    kwargs = {"shape": shape, "dtype": dtype, "key": mx.random.key(seed), "stream": mx.cpu}
                    if operation == "uniform":
                        result = mx.random.uniform(low=-2., high=3., **kwargs)
                    elif operation == "normal":
                        result = mx.random.normal(loc=.25, scale=1.5, **kwargs)
                    elif operation == "normal_broadcast":
                        loc = mx.array([-.5,0.,.5]) if shape else mx.array(-.5)
                        scale = mx.array([1.,2.,.5]) if shape else mx.array(2.)
                        result = mx.random.normal(loc=loc, scale=scale, **kwargs)
                    elif operation == "laplace":
                        result = mx.random.laplace(loc=.25, scale=1.5, **kwargs)
                    elif operation == "truncated_normal":
                        result = mx.random.truncated_normal(lower=-1.,upper=2., **kwargs)
                    else:
                        result = mx.random.gumbel(**kwargs)
                    mx.eval(result)
                    distributions.append("\t".join([operation,str(seed),str(dtype).removeprefix('mlx.core.'),','.join(map(str,shape)) or '-',str(result.dtype).removeprefix('mlx.core.'),','.join(map(str,result.shape)) or '-',','.join(map(repr,result.reshape(-1).tolist())) or '-']))
            for operation in ["bernoulli", "randint"]:
                kwargs = {"shape": shape, "key": mx.random.key(seed), "stream": mx.cpu}
                if operation == "bernoulli":
                    result = mx.random.bernoulli(p=.375,**kwargs)
                elif operation == "randint":
                    result = mx.random.randint(low=-3,high=7,dtype=mx.int32,**kwargs)
                mx.eval(result)
                distributions.append("\t".join([operation,str(seed),'-',','.join(map(str,shape)) or '-',str(result.dtype).removeprefix('mlx.core.'),','.join(map(str,result.shape)) or '-',','.join(str(int(x)) for x in result.reshape(-1).tolist()) or '-']))
    distributions_path = args.output / "mlx0325-distributions.tsv"
    distributions_path.write_text("\n".join(distributions) + "\n")
    permutations = ["# seed\tmode\taxis\toutput_shape\tvalues"]
    multivariate = ["# seed\tshape\toutput_shape\tvalues"]
    for seed in [0,42,2**64-1]:
        for mode, axis in [("arange",0),("array",0),("array",1),("array",-1)]:
            x = 6 if mode == "arange" else mx.array([[0.,1.,2.],[3.,4.,5.]])
            out = mx.random.permutation(x,axis=axis,key=mx.random.key(seed),stream=mx.cpu)
            mx.eval(out)
            permutations.append("\t".join([str(seed),mode,str(axis),','.join(map(str,out.shape)),','.join(map(repr,out.reshape(-1).tolist()))]))
        for shape in [(),(3,),(0,)]:
            out = mx.random.multivariate_normal(mx.array([1.,-1.]),mx.array([[1.,.25],[.25,2.]]),shape=shape,key=mx.random.key(seed),stream=mx.cpu)
            mx.eval(out)
            multivariate.append("\t".join([str(seed),','.join(map(str,shape)) or '-',','.join(map(str,out.shape)),','.join(map(repr,out.reshape(-1).tolist())) or '-']))
    for name, content in [("permutation",permutations),("multivariate",multivariate)]:
        (args.output/f"mlx0325-{name}.tsv").write_text('\n'.join(content)+'\n')
    edge = ["# scenario\tseed\tshape\tdtype\tlogits\taxis\tmode\targument\toutput_shape\toutput_values"]
    for seed in [0,42,2**64-1]:
        for scenario, values, dtype, mode, arg in [
            ("vector",[1.,0.,-1.],mx.float32,"default","-"),
            ("inverse_cdf",[1.,0.,-1.],mx.float32,"samples","7"),
            ("broadcast_cdf",[1.,0.,-1.],mx.float32,"shape","2,3"),
            ("infinite",[float('inf'),0.,float('inf')],mx.float32,"samples","7"),
            ("negative_infinite",[float('-inf')]*3,mx.float32,"samples","7"),
            ("empty_samples",[1.,0.,-1.],mx.float32,"samples","0"),
            ("integer",[1,0,-1],mx.int32,"samples","7")]:
            logits = mx.array(values,dtype=dtype)
            kwargs = {"axis":-1,"key":mx.random.key(seed),"stream":mx.cpu}
            if mode=="samples":kwargs["num_samples"]=int(arg)
            if mode=="shape":kwargs["shape"]=tuple(map(int,arg.split(',')))
            out=mx.random.categorical(logits,**kwargs)
            mx.eval(out)
            edge.append('\t'.join([scenario,str(seed),'3',str(dtype).removeprefix('mlx.core.'),','.join(map(str,values)),'-1',mode,arg,','.join(map(str,out.shape)) or '-',','.join(map(str,out.reshape(-1).tolist())) or '-']))
    (args.output/'mlx0325-categorical-edge.tsv').write_text('\n'.join(edge)+'\n')
    complex_normal = ['# seed\tshape\tmode\treal\timag']
    for seed in [0,42,2**64-1]:
        for shape in [(),(2,3),(0,3)]:
            for mode in ['scalar','absent','broadcast']:
                kwargs={'shape':shape,'dtype':mx.complex64,'key':mx.random.key(seed),'stream':mx.cpu}
                if mode=='scalar':kwargs.update(loc=.25,scale=1.5)
                if mode=='broadcast':kwargs.update(loc=mx.array(.25),scale=mx.array(1.5))
                out=mx.random.normal(**kwargs)
                real,imag=mx.real(out,stream=mx.cpu),mx.imag(out,stream=mx.cpu)
                mx.eval(real,imag)
                complex_normal.append('\t'.join([str(seed),','.join(map(str,shape)) or '-',mode,*[','.join(map(repr,a.reshape(-1).tolist())) or '-' for a in (real,imag)]]))
    (args.output/'mlx0325-complex-normal.tsv').write_text('\n'.join(complex_normal)+'\n')
    provenance = {"version": mx.__version__, "backend": "cpu", "integer_comparison": "exact", "fixture_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    provenance["categorical_cases"] = len(categorical) - 1
    provenance["categorical_sha256"] = hashlib.sha256(categorical_path.read_bytes()).hexdigest()
    provenance["distribution_cases"] = len(distributions) - 1
    provenance["distributions_sha256"] = hashlib.sha256(distributions_path.read_bytes()).hexdigest()
    provenance["floating_policy"] = {"float32":{"atol":1e-6,"rtol":1e-5},"float16":{"atol":1e-3,"rtol":1e-3},"bfloat16":{"atol":1e-2,"rtol":1e-2}}
    provenance["policy_sources"] = {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [upstream,blas]}
    provenance["all_generated_fixtures"] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in args.output.glob('*.tsv')}
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance))


if __name__ == "__main__":
    main()
