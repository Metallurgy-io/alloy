#!/usr/bin/env python3
"""Exact-word references for pinned Arange/RandomBits serialized primitives.

Arange nodes without inputs would be constant-folded by normal export. Build
minimal version-locked wire graphs, then evaluate them in independent MLX0.32.5.
No production numerical implementation or native dependency is imported here.
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
import struct
from pathlib import Path

SIZES = {0:1,1:1,2:2,3:4,4:8,5:1,6:2,7:4,8:8,9:2,10:4,11:8,12:2,13:8}


def vector(kind, values):
    return struct.pack('<Q',len(values))+b''.join(struct.pack('<'+kind,v) for v in values)


def string(value):
    value=value.encode()
    return struct.pack('<Q',len(value))+value


def spec(shape, dtype):
    return vector('i',shape)+struct.pack('<iB',dtype,SIZES[dtype])


def graph(backend, primitive, state, shape, dtype, key_shape=None, transform=None):
    inputs=[] if key_shape is None else [100]
    header=string('0.32.5')+struct.pack('<iB',1,0)+string('')+vector('Q',[])
    header+=vector('Q',inputs)+struct.pack('<Q',len(inputs))
    if inputs: header+=spec(key_shape,3)
    header+=vector('Q',[200])
    stream=struct.pack('<iii',0,int(backend=='Gpu'),0)
    nodes=[]
    if inputs: nodes.append(struct.pack('<QBB',100,0,0))
    def node(identity,name,state,arguments,out_shape,out_dtype):
        return struct.pack('<QB',identity,1)+vector('Q',arguments)+stream+string(name)+state+struct.pack('<Q',0)+spec(out_shape,out_dtype)
    real_inputs=inputs
    if transform:
        name,metadata,out_shape=transform
        nodes.append(node(150,name,metadata,inputs,out_shape,3))
        real_inputs=[150]
    nodes.append(node(200,primitive,state,real_inputs,shape,dtype))
    return header+struct.pack('<Q',len(nodes))+b''.join(nodes)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--family',choices=('arange','all'),default='all')
    args=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    if args.output.exists() or args.output.resolve().is_relative_to(root):
        p.error('requires a new external output directory')
    import mlx.core as mx
    assert mx.__version__==importlib.metadata.version('mlx')=='0.32.5'
    assert mx.metal.is_available(), 'Metal required'
    args.output.mkdir(parents=True)
    rows=[]
    guarded=[]
    split_oracles=0
    def shape_text(shape): return ','.join(map(str,shape)) or '-'
    def words(value,dtype):
        with mx.stream(mx.cpu):
            unsigned={1:mx.uint8,2:mx.uint16,4:mx.uint32,8:mx.uint64}[SIZES[dtype]]
            return value.view(unsigned).reshape(-1).tolist()
    cases=[
        ('Ascending',0.,4.,1.,10), ('Descending',4.,0.,-1.,10),
        ('Fractional',0.,2.,0.5,10), ('Empty',4.,0.,1.,10), ('Equal',1.,1.,1.,10),
        ('Half',-1.,1.,0.5,9), ('BFloat',-1.,1.,0.5,12),
        ('I8',-3.,4.,2.,5), ('I16',-3.,4.,2.,6), ('I32',-3.,4.,2.,7), ('I64',-3.,4.,2.,8),
        ('U8',2.,10.,2.,1), ('U16',2.,10.,2.,2), ('U32',2.,10.,2.,3), ('U64',2.,10.,2.,4),
        ('FractionalInteger',0.25,4.25,1.,7),
        ('WideU64',float(2**63),float(2**63+8192),2048.,4),
    ]
    dtypes={1:mx.uint8,2:mx.uint16,3:mx.uint32,4:mx.uint64,5:mx.int8,6:mx.int16,7:mx.int32,8:mx.int64,9:mx.float16,10:mx.float32,11:mx.float64,12:mx.bfloat16}
    for backend,device in [('Cpu',mx.cpu),('Gpu',mx.gpu)]:
        with mx.stream(mx.new_stream(device)):
            aranges=cases+([('Double',0.,2.,0.5,11)] if backend=='Cpu' else [])
            for name,start,stop,step,dtype in aranges:
                shape=[max(math.ceil((stop-start)/step),0)]
                path=args.output/f'{backend}-Arange{name}.mlxfn'
                path.write_bytes(graph(backend,'Arange',struct.pack('<ddd',start,stop,step),shape,dtype))
                result=mx.import_function(str(path))()[0]
                oracle=mx.arange(start,stop,step,dtype=dtypes[dtype])
                mx.eval(result,oracle)
                expected=words(result,dtype)
                assert expected==words(oracle,dtype), path.name
                rows.append('\t'.join([path.name,str(dtype),shape_text(shape),'none','-',','.join(format(v,'x') for v in expected) or '-']))
    if args.family=='all':
        for backend,device in [('Cpu',mx.cpu),('Gpu',mx.gpu)]:
            with mx.stream(mx.new_stream(device)):
                for width,dtype in [(1,1),(2,2),(4,3)]:
                    key_layouts=[('N'+str(n),[2],[0,42],[n],None) for n in [0,1,2,3,4,5,7,8,9,12]]
                    key_layouts += [
                        ('Scalar',[2],[0,42],[],None),
                        ('Batch',[3,2],[0,1,2,3,0xffffffff,42],[3,3],None),
                        ('NestedBatch',[2,3,2],list(range(12)),[2,3,4],None),
                        ('EmptyBatch',[0,2],[],[0,5],None),
                        ('StridedKeys',[2,3],[0,1,2,3,4,5],[3,4],('Transpose',vector('i',[1,0]),[3,2])),
                        ('BroadcastKeys',[1,2],[0,42],[3,4],('Broadcast',vector('i',[3,2]),[3,2])),
                    ]
                    for name,key_shape,key_values,shape,transform in key_layouts:
                        key=mx.array(key_values,dtype=mx.uint32).reshape(key_shape)
                        actual_key=key
                        if transform:
                            actual_key=key.T if transform[0]=='Transpose' else mx.broadcast_to(key,transform[2])
                        path=args.output/f'{backend}-Random{width}-{name}.mlxfn'
                        path.write_bytes(graph(backend,'RandomBits',vector('i',shape)+struct.pack('<i',width),shape,dtype,key_shape,transform))
                        count=math.prod(shape)
                        keys=math.prod(actual_key.shape)//2
                        per_key=count*width//keys if keys else 0
                        if count and backend=='Gpu' and per_key%4 and math.ceil(per_key/4)%2:
                            # Source-qualified policy rejection. Never evaluate a
                            # known unbounded tail in the independent Metal kernel.
                            guarded.append(path.name+'\tunaligned Metal random tail')
                            continue
                        result=mx.import_function(str(path))(key)[0]
                        mx.eval(result)
                        expected=words(result,dtype)
                        if count and per_key%8==0:
                            flat=actual_key.reshape(-1,2)
                            oracle=mx.vmap(lambda k:mx.random.split(k,per_key//8))(flat)
                            oracle=oracle.view(dtypes[dtype]).reshape(shape)
                            mx.eval(oracle)
                            assert expected==words(oracle,dtype),path.name
                            split_oracles+=1
                        rows.append('\t'.join([path.name,str(dtype),shape_text(shape),shape_text(key_shape),','.join(format(v,'x') for v in key_values) or '-',','.join(format(v,'x') for v in expected) or '-']))
    data=('\n'.join(rows)+'\n').encode()
    (args.output/'outputs.tsv').write_bytes(data)
    (args.output/'guarded.tsv').write_text('\n'.join(guarded)+('\n' if guarded else ''))
    (args.output/'provenance.json').write_text(json.dumps({'mlx_version':mx.__version__,'method':'minimal pinned wire graphs evaluated by independent MLX; Arange also compared to public arange; aligned random cases also compared to public split','cases':len(rows),'guarded':guarded,'public_split_oracles':split_oracles,'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'outputs_sha256':hashlib.sha256(data).hexdigest(),'files':{x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in args.output.glob('*.mlxfn')}},indent=2)+'\n')
    print(json.dumps({'cases':len(rows),'guarded':len(guarded),'split_oracles':split_oracles,'output':str(args.output)}))


if __name__=='__main__':
    main()
