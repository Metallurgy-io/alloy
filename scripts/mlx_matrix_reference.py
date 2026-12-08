#!/usr/bin/env python3
"""Pinned independent native matrix composition contracts (safe metadata only)."""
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
    rows=['# op\ta\tb\targument\toutputs_or_ERROR']
    def numbers(values):return ','.join(repr(float(v)) for v in values) or '-'
    def encode(a):
        with mx.stream(mx.cpu):return ':'.join([str(a.dtype).removeprefix('mlx.core.'),','.join(map(str,a.shape)) or '-',numbers(mx.real(a).reshape(-1).tolist()),numbers(mx.imag(a).reshape(-1).tolist())])
    def tensor(shape,dtype):
        n=1
        for d in shape:n*=d
        values=[complex(i+1,i%3-1) if dtype==mx.complex64 else i+1 for i in range(n)]
        return mx.array(values,dtype=dtype).reshape(shape)
    with mx.stream(mx.cpu):
        for dtype in (mx.float32,mx.float16,mx.bfloat16,mx.int32,mx.uint32,mx.bool_,mx.complex64):
            for ad,bd in [((2,3),(3,2)),((2,3),(2,3)),((3,),(3,)),((),(2,3)),((0,3),(3,2)),((2,2,3),(3,2))]:
                for btype in (dtype,mx.float32):
                    a,b=tensor(ad,dtype),tensor(bd,btype)
                    cases=[('outer','-'),('inner','-'),('addmm','1.5,-0.25')]+[('vecdot',str(axis)) for axis in (-1,0,99)]+[('tensordot_count',str(n)) for n in (-1,0,1,2,99)]+[('tensordot','empty/empty'),('tensordot','empty/0')]
                    if ad and bd:cases += [('tensordot','-1/-1'),('tensordot','-1/0'),('tensordot','0,0/0,0')]
                    for op,arg in cases:
                        try:
                            if op in ('outer','inner'):result=getattr(mx,op)(a,b)
                            elif op=='addmm':result=mx.addmm(mx.array(1.,dtype=dtype),a,b,alpha=1.5,beta=-.25)
                            elif op=='vecdot':result=mx.vecdot(a,b,axis=int(arg))
                            elif op=='tensordot_count':result=mx.tensordot(a,b,axes=int(arg))
                            else:
                                left,right=arg.split('/');axis=lambda s:[] if s=='empty' else list(map(int,s.split(',')))
                                result=mx.tensordot(a,b,axes=(axis(left),axis(right)))
                            mx.eval(result);out=encode(result)
                        except Exception:out='ERROR'
                        rows.append('\t'.join([op,encode(a),encode(b),arg,out]))
        a,b=tensor((2,3),mx.float32),tensor((3,2),mx.float32)
        def function(a,b):return mx.addmm(mx.array(1.),a,b,alpha=1.5,beta=-.25)+mx.tensordot(a,b,axes=1)
        for mode in ('jvp','vjp'):
            result=getattr(mx,mode)(function,[a,b],[mx.ones_like(a),mx.ones_like(b)] if mode=='jvp' else [mx.ones((2,2))]);outputs=[*result[0],*result[1]];mx.eval(*outputs)
            rows.append('\t'.join([mode,encode(a),encode(b),'-',';'.join(encode(x) for x in outputs)]))
    args.output.mkdir(parents=True,exist_ok=True);path=args.output/'mlx0325-matrix.tsv';path.write_text('\n'.join(rows)+'\n')
    meta={'mlx_version':mx.__version__,'reference_backend':'cpu','cases':len(rows)-1,'fixture_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'scope':'Selected scalar/vector/matrix/batch/empty,mixed dtype,complex conjugation,matrix errors and composed JVP/VJP. Unsafe native out-of-bounds tensor axes and overflow are tested only through Rust guards.'};(args.output/'provenance.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta))


if __name__=='__main__':main()
