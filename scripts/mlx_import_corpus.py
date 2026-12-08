#!/usr/bin/env python3
"""Build bounded malformed-import fixtures from an independently exported Add."""
import argparse
import hashlib
import json
import struct
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--additional-valid', type=Path, action='append', default=[],
                        help='additional independent valid exports, each also tested at every truncation')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.output.exists() or args.output.resolve().is_relative_to(root):
        parser.error('requires a new external output directory')
    data = args.input.read_bytes()
    offset = 0
    fields = {}

    def read(kind, name):
        nonlocal offset
        fields[name] = offset
        value = struct.unpack_from('<' + kind, data, offset)[0]
        offset += struct.calcsize('<' + kind)
        return value

    def string(name):
        nonlocal offset
        length = read('Q', name + '_length')
        value = data[offset:offset + length].decode()
        offset += length
        return value

    def vector(kind, name):
        return [read(kind, f'{name}_{i}') for i in range(read('Q', name + '_count'))]

    def array(name):
        return vector('i', name + '_shape'), read('i', name + '_dtype'), read('B', name + '_dtype_size')

    assert string('version') == '0.32.5'
    assert read('i', 'function_count') == 1
    assert read('B', 'shapeless') == 0
    assert string('metadata') == ''
    assert read('Q', 'kwargs_count') == 0
    assert len(vector('Q', 'input_ids')) == 1
    assert read('Q', 'inputs_count') == 1
    assert array('input_0') == ([4], 10, 4)
    assert len(vector('Q', 'output_ids')) == 1
    assert read('Q', 'tape_size') == 2
    for i in range(2):
        read('Q', f'node_{i}_id')
        primitive = read('B', f'node_{i}_primitive')
        assert primitive == i
        if primitive:
            assert len(vector('Q', f'node_{i}_inputs')) == 2
            for field in ('stream', 'device', 'device_index'):
                read('i', f'node_{i}_{field}')
            assert string(f'node_{i}_name') == 'Add'
            assert read('Q', f'node_{i}_siblings') == 0
            assert array(f'node_{i}_output') == ([4], 10, 4)
        else:
            assert read('B', f'node_{i}_constant') == 0
    assert offset == len(data)
    args.output.mkdir(parents=True)
    manifest = []

    def save(name, contents, expected):
        (args.output / (name + '.mlxfn')).write_bytes(contents)
        manifest.append({'name': name, 'expected': expected, 'sha256': hashlib.sha256(contents).hexdigest()})

    def mutate(name, field, kind, value, expected):
        contents = bytearray(data)
        struct.pack_into('<' + kind, contents, fields[field], value)
        save(name, contents, expected)

    for length in range(len(data)):
        save(f'truncated-{length}', data[:length], 'ERROR')
    for name, field, kind, value, expected in [
        ('bad-bool','shapeless','B',2,'Invalid Boolean encoding'),
        ('negative-count','function_count','i',-1,'Invalid function count'),
        ('huge-count','function_count','i',2**31-1,'Invalid function count'),
        ('huge-vector','inputs_count','Q',2**64-1,'Invalid container size'),
        ('negative-shape','input_0_shape_0','i',-1,'Invalid or overflowing shape'),
        ('bad-dtype','input_0_dtype','i',99,'Invalid dtype encoding'),
        ('bad-dtype-size','input_0_dtype_size','B',0,'Invalid dtype encoding'),
        ('huge-tape','tape_size','Q',2**64-1,'Invalid tape size'),
        ('bad-node-bool','node_1_primitive','B',2,'Invalid Boolean encoding'),
        ('negative-stream','node_1_stream','i',-1,'Invalid stream/device metadata'),
        ('bad-device-type','node_1_device','i',99,'Invalid stream/device metadata'),
        ('negative-device-index','node_1_device_index','i',-1,'Invalid stream/device metadata'),
        ('unavailable-device-index','node_1_device_index','i',2**31-1,'Serialized device is unavailable'),
        ('undefined-primitive-input','node_1_inputs_0','Q',2**64-1,'Undefined graph identity'),
        ('undefined-output','output_ids_0','Q',2**64-1,'Undefined graph identity'),
        ('invalid-placeholder','node_0_id','Q',2**64-1,'Invalid placeholder identity'),
        ('wrong-output-shape','node_1_output_shape_0','i',5,'Inconsistent elementwise output metadata'),
        ('wrong-output-dtype','node_1_output_dtype','i',3,'Inconsistent elementwise output metadata'),
    ]:
        mutate(name, field, kind, value, expected)
    overflow_shape = struct.pack('<Qiii', 3, 2**31-1, 2**31-1, 2**31-1)
    save('overflow-shape', data[:fields['input_0_shape_count']] + overflow_shape + data[fields['input_0_dtype']:], 'Invalid or overflowing shape')
    primary = struct.unpack_from('<Q', data, fields['node_1_id'])[0]
    input_id = struct.unpack_from('<Q', data, fields['input_ids_0'])[0]
    for arity in (0,1,3):
        replacement = struct.pack('<Q',arity) + struct.pack('<Q',input_id)*arity
        save(f'wrong-input-arity-{arity}',data[:fields['node_1_inputs_count']]+replacement+data[fields['node_1_stream']:],'Invalid elementwise primitive arity')
    # Replace the stateless Add node with stateful native nodes. No candidate
    # operation is evaluated; these files exercise metadata checks before use.
    one_input = data[:fields['node_1_inputs_count']] + struct.pack('<QQ',1,input_id)
    stream_data = data[fields['node_1_stream']:fields['node_1_name_length']]
    output_data = data[fields['node_1_siblings']:]
    for name, primitive, state, expected in [
        ('transpose-out-of-range','Transpose',struct.pack('<Qi',1,1),'Invalid transpose axes'),
        ('transpose-negative','Transpose',struct.pack('<Qi',1,-1),'Invalid transpose axes'),
        ('transpose-wrong-rank','Transpose',struct.pack('<Qii',2,0,0),'Invalid transpose axes'),
        ('reshape-negative','Reshape',struct.pack('<Qi',1,-2),'Invalid reshape dimensions'),
        ('reshape-double-infer','Reshape',struct.pack('<Qii',2,-1,-1),'Invalid reshape dimensions'),
        ('reshape-overflow','Reshape',struct.pack('<Qiii',3,2**31-1,2**31-1,2**31-1),'Invalid or overflowing shape'),
        ('reshape-size-mismatch','Reshape',struct.pack('<Qi',1,5),'Cannot reshape array'),
        ('astype-output-mismatch','AsType',struct.pack('<iB',3,4),'Inconsistent stateful output metadata'),
        ('broadcast-negative-shape','Broadcast',struct.pack('<Qi',1,-1),'Invalid or overflowing shape'),
        ('broadcast-incompatible-shape','Broadcast',struct.pack('<Qi',1,3),'cannot be broadcast'),
        ('broadcast-output-mismatch','Broadcast',struct.pack('<Qii',2,1,4),'Inconsistent broadcast/reduce/slice output metadata'),
        ('broadcast-ignore-positive','BroadcastAxes',struct.pack('<Qi',1,0),'Invalid broadcast ignore axes'),
        ('broadcast-ignore-out-of-range','BroadcastAxes',struct.pack('<Qi',1,-2),'Invalid broadcast ignore axes'),
        ('broadcast-ignore-duplicate','BroadcastAxes',struct.pack('<Qii',2,-1,-1),'Invalid broadcast ignore axes'),
        ('reduce-invalid-kind','Reduce',struct.pack('<iQi',99,1,0),'Invalid reduction state'),
        ('reduce-empty-axes','Reduce',struct.pack('<iQ',2,0),'Invalid reduction state'),
        ('reduce-negative-axis','Reduce',struct.pack('<iQi',2,1,-1),'Invalid reduction axes'),
        ('reduce-out-of-range-axis','Reduce',struct.pack('<iQi',2,1,1),'Invalid reduction axes'),
        ('reduce-duplicate-axis','Reduce',struct.pack('<iQii',2,2,0,0),'Invalid reduction axes'),
        ('reduce-output-mismatch','Reduce',struct.pack('<iQi',2,1,0),'Inconsistent broadcast/reduce/slice output metadata'),
        ('slice-zero-stride','Slice',struct.pack('<QiQiQi',1,0,1,4,1,0),'Invalid slice stride'),
        ('slice-minimum-stride','Slice',struct.pack('<QiQiQi',1,0,1,4,1,-2**31),'Invalid slice stride'),
        ('slice-invalid-start','Slice',struct.pack('<QiQiQi',1,5,1,4,1,1),'Invalid slice start'),
        ('slice-invalid-rank','Slice',struct.pack('<QQiQi',0,1,4,1,1),'Invalid slice metadata rank'),
        ('slice-output-mismatch','Slice',struct.pack('<QiQiQi',1,0,1,2,1,1),'Inconsistent broadcast/reduce/slice output metadata'),
        ('valid-slice-reverse','Slice',struct.pack('<QiQiQi',1,3,1,-5,1,-1),'OK'),
    ]:
        encoded_name = primitive.encode()
        save(name,one_input+stream_data+struct.pack('<Q',len(encoded_name))+encoded_name+state+output_data,expected)
    empty_input = bytearray(one_input)
    struct.pack_into('<i',empty_input,fields['input_0_shape_0'],0)
    for name, kind in [('reduce-empty-min',4),('reduce-empty-max',5)]:
        primitive = b'Reduce'
        state = struct.pack('<iQi',kind,1,0)
        save(name,bytes(empty_input)+stream_data+struct.pack('<Q',len(primitive))+primitive+state+output_data,'Empty min/max reduction axis')
    def vec(kind, values):
        return struct.pack('<Q',len(values))+b''.join(struct.pack('<'+kind,v) for v in values)

    def spec(shape, dtype=10, payload=None):
        sizes={0:1,1:1,2:2,3:4,4:8,5:1,6:2,7:4,8:8,9:2,10:4,11:8,12:2,13:8}
        return vec('i',shape)+struct.pack('<iB',dtype,sizes[dtype])

    def graph(name, primitive, state, inputs, outputs, error, metal_error=None):
        # Fresh minimal tape with typed placeholders. Invalid graphs are only
        # imported, never evaluated. Independent Python generates valid graphs.
        ids=list(range(100,100+len(inputs))); out_ids=list(range(200,200+len(outputs)))
        header=data[:fields['kwargs_count']]+struct.pack('<Q',0)
        placeholders=[(i,s) for i,s in zip(ids,inputs) if len(s)==2]
        header+=vec('Q',[i for i,_ in placeholders])+struct.pack('<Q',len(placeholders))+b''.join(spec(*s) for _,s in placeholders)+vec('Q',[200])
        tape=struct.pack('<Q',len(inputs)+1)
        for i,s in zip(ids,inputs):
            tape+=struct.pack('<QBB',i,0,int(len(s)==3))
            if len(s)==3: tape+=spec(*s)+s[2]
        prefix=struct.pack('<QB',200,1)+vec('Q',ids)
        node=prefix+stream_data
        encoded=primitive.encode(); node+=struct.pack('<Q',len(encoded))+encoded+state
        if len(outputs)==1: node+=struct.pack('<Q',0)+spec(*outputs[0])
        else: node+=struct.pack('<Q',len(outputs)-1)+vec('Q',out_ids)+struct.pack('<Q',len(outputs))+b''.join(vec('i',s[0]) for s in outputs)+struct.pack('<Q',len(outputs))+b''.join(spec([],s[1])[-5:] for s in outputs)
        save(name,header+tape+node,error)
        metal_node=prefix+struct.pack('<iii',0,1,0)+node[len(prefix)+len(stream_data):]
        save(name+'-metal',header+tape+metal_node,error if metal_error is None else metal_error)

    def conv_state(strides=(1,),lo=(0,),hi=(0,),kd=(1,),id=(1,),groups=1,flip=False):
        return b''.join(vec('i',v) for v in [strides,lo,hi,kd,id])+struct.pack('<i?',groups,flip)
    def fft_state(axes=(0,),inverse=False,real=False,odd=False):
        return vec('Q',axes)+struct.pack('<???',inverse,real,odd)
    conv_in=([1,4,1],10); conv_w=([1,2,1],10); conv_out=([1,3,1],10)
    for name,state,ins,outs,error in [
        ('arity',conv_state(),[conv_in],[conv_out],'Invalid additional primitive arity'),
        ('rank',conv_state(),[([4],10),conv_w],[conv_out],'Invalid convolution input metadata'),
        ('weight-rank',conv_state(),[conv_in,([2,1],10)],[conv_out],'Invalid convolution input metadata'),
        ('dtype',conv_state(),[conv_in,([1,2,1],9)],[conv_out],'Invalid convolution input metadata'),
        ('integer',conv_state(),[([1,4,1],7),([1,2,1],7)],[([1,3,1],7)],'Invalid convolution input metadata'),
        ('groups-zero',conv_state(groups=0),[conv_in,conv_w],[conv_out],'Invalid convolution groups or channels'),
        ('groups-negative',conv_state(groups=-1),[conv_in,conv_w],[conv_out],'Invalid convolution groups or channels'),
        ('channels',conv_state(),[conv_in,([1,2,2],10)],[conv_out],'Invalid convolution groups or channels'),
        ('groups-output',conv_state(groups=2),[([1,4,2],10),([3,2,1],10)],[([1,3,3],10)],'Invalid convolution groups or channels'),
        ('zero-channels',conv_state(),[([1,4,0],10),([1,2,0],10)],[conv_out],'Invalid convolution groups or channels'),
        ('zero-spatial',conv_state(),[([1,0,1],10),conv_w],[conv_out],'Invalid convolution spatial state'),
        ('zero-filter',conv_state(),[conv_in,([1,0,1],10)],[conv_out],'Invalid convolution spatial state'),
        ('large-filter',conv_state(),[conv_in,([1,5,1],10)],[conv_out],'Convolution kernel exceeds padded input'),
        ('output-shape',conv_state(),[conv_in,conv_w],[([1,4,1],10)],'Inconsistent additional output metadata'),
        ('output-dtype',conv_state(),[conv_in,conv_w],[([1,3,1],9)],'Inconsistent additional output metadata'),
        ('overflow-lcm',conv_state(kd=(50001,),id=(50000,)),[([1,3,1],10),([1,2,1],10)],[([1,1,1],10)],'convolution index arithmetic capacity'),
        ('overflow-dilation',conv_state(id=(2147483647,)),[conv_in,conv_w],[conv_out],'convolution index arithmetic capacity'),
        ('overflow-padding',conv_state(lo=(2147483647,)),[conv_in,conv_w],[conv_out],'convolution index arithmetic capacity'),
        ('overflow-workspace',conv_state(),[([1,100000,1],10),([1,50000,1],10)],[([1,50001,1],10)],'convolution workspace capacity'),
    ]:
        graph('conv-'+name,'Convolution',state,ins,outs,error)
    for field in ['strides','lo','hi','kd','id']:
        for values in [(),(1,1)]:
            graph('conv-'+field+'-length'+str(len(values)),'Convolution',conv_state(**{field:values}),[conv_in,conv_w],[conv_out],'Invalid convolution parameter lengths')
        for value in ([0,-1] if field in ['strides','kd','id'] else [-1]):
            graph('conv-'+field+'-value'+str(value),'Convolution',conv_state(**{field:(value,)}),[conv_in,conv_w],[conv_out],'Invalid convolution spatial state')
    graph('conv-metal-padded-capacity','Convolution',conv_state(),[([1,100000000,1],10),([1,1,1],10)],[([1,100000000,1],10)],'OK','Metal convolution padded capacity')
    graph('conv-metal-transform-capacity','Convolution',conv_state(strides=(1,1),lo=(0,0),hi=(0,0),kd=(1,1),id=(1,1)),[([1,64,64,1024],10),([32768,3,3,1024],10)],[([1,62,62,32768],10)],'OK','Metal convolution transformed capacity')
    graph('conv-3d-groups','Convolution',conv_state(strides=(1,1,1),lo=(0,0,0),hi=(0,0,0),kd=(1,1,1),id=(1,1,1),groups=2),[([1,2,2,2,2],10),([2,1,1,1,1],10)],[([1,2,2,2,2],10)],'Invalid convolution groups or channels')
    graph('fft-metal-capacity','FFT',fft_state(),[([2**29],13)],[([2**29],13)],'OK','Metal FFT workspace capacity')
    graph('hadamard-no-input','Hadamard',struct.pack('<f',1),[],[([4],10)],'Invalid additional primitive arity')
    c4=([4],13); r4=([4],10)
    for name,state,ins,outs,error in [
        ('arity',fft_state(),[],[c4],'Invalid additional primitive arity'),
        ('scalar',fft_state(),[([],13)],[([],13)],'Invalid FFT state'),
        ('no-axes',fft_state(()),[c4],[c4],'Invalid FFT state'),
        ('axis-outside',fft_state((1,)),[c4],[c4],'Invalid FFT axes or lengths'),
        ('axis-overflow',fft_state((2**64-1,)),[c4],[c4],'Invalid FFT axes or lengths'),
        ('duplicate-axis',fft_state((0,0)),[([2,2],13)],[([2,2],13)],'Invalid FFT axes or lengths'),
        ('zero-axis',fft_state(),[([0],13)],[([0],13)],'Invalid FFT axes or lengths'),
        ('odd-complex',fft_state(odd=True),[c4],[c4],'Invalid FFT state'),
        ('odd-forward-real',fft_state(real=True,odd=True),[r4],[([3],13)],'Invalid FFT state'),
        ('complex-input',fft_state(),[r4],[c4],'Invalid FFT input dtype'),
        ('real-input',fft_state(real=True),[c4],[([3],13)],'Invalid FFT input dtype'),
        ('inverse-real-input',fft_state(real=True,inverse=True),[r4],[([6],10)],'Invalid FFT input dtype'),
        ('output-shape',fft_state(),[c4],[([3],13)],'Inconsistent additional output metadata'),
        ('output-dtype',fft_state(),[c4],[r4],'Inconsistent additional output metadata'),
        ('real-shape',fft_state(real=True),[r4],[c4],'Inconsistent additional output metadata'),
        ('inverse-even-zero',fft_state(real=True,inverse=True),[([1],13)],[([0],10)],'Invalid FFT real output length'),
        ('inverse-overflow',fft_state(real=True,inverse=True),[([2147483647],13)],[r4],'Invalid FFT real output length'),
    ]:
        graph('fft-'+name,'FFT',state,ins,outs,error)
    for name,shape,dtype,scale,out_shape,out_type,error in [
        ('scalar',[],10,1.,[],10,'Invalid Hadamard input metadata'),
        ('empty',[0],10,1.,[0],10,'Invalid Hadamard input metadata'),
        ('identity',[1],10,1.,[1],10,'Invalid Hadamard input metadata'),
        ('integer',[4],7,1.,[4],7,'Invalid Hadamard input metadata'),
        ('complex',[4],13,1.,[4],13,'Invalid Hadamard input metadata'),
        ('length',[3],10,1.,[3],10,'Invalid Hadamard length decomposition'),
        ('residual',[36],10,1.,[36],10,'Invalid Hadamard length decomposition'),
        ('capacity',[2**27],10,1.,[2**27],10,'Invalid Hadamard scale or capacity'),
        ('inf',[4],10,float('inf'),[4],10,'Invalid Hadamard scale or capacity'),
        ('nan',[4],10,float('nan'),[4],10,'Invalid Hadamard scale or capacity'),
        ('output-shape',[4],10,1.,[2],10,'Inconsistent additional output metadata'),
        ('output-dtype',[4],10,1.,[4],9,'Inconsistent additional output metadata'),
    ]:
        graph('hadamard-'+name,'Hadamard',struct.pack('<f',scale),[(shape,dtype)],[(out_shape,out_type)],error)
    f4=([4],10); i2=([2],7); f2=([2],10)
    for name,primitive,state,ins,outs,error in [
        ('view-no-input','View',spec([],3)[-5:],[],[([4],3)],'Invalid additional primitive arity'),
        ('view-extra-input','View',spec([],3)[-5:],[f4,f4],[([4],3)],'Invalid additional primitive arity'),
        ('view-scalar-width','View',spec([],1)[-5:],[([],10)],[([],1)],'Invalid scalar view width'),
        ('view-indivisible','View',spec([],3)[-5:],[([3],1)],[([1],3)],'Indivisible view last dimension'),
        ('view-expanded-overflow','View',spec([],1)[-5:],[([2**30],11)],[([4],1)],'Overflowing view last dimension'),
        ('view-output-shape','View',spec([],3)[-5:],[f4],[([3],3)],'Inconsistent additional output metadata'),
        ('view-output-dtype','View',spec([],3)[-5:],[f4],[f4],'Inconsistent additional output metadata'),
        ('view-invalid-bool-integer','View',spec([],0)[-5:],[([1],3,struct.pack('<I',2))],[([4],0)],'Invalid Boolean view representation'),
        ('view-invalid-bool-float','View',spec([],0)[-5:],[([],10,struct.pack('<f',1))],[([4],0)],'Invalid scalar view width'),
        ('view-invalid-bool-float-bytes','View',spec([],0)[-5:],[([1],10,struct.pack('<f',1))],[([4],0)],'Invalid Boolean view representation'),
        ('depends-no-input','Depends',b'',[],[f4],'Invalid depends arity'),
        ('depends-no-dependency','Depends',b'',[f4],[f4],'Invalid depends arity'),
        ('depends-output-count','Depends',b'',[f4,f4],[f4,f4],'Invalid depends arity'),
        ('depends-output-shape','Depends',b'',[f4,f4],[f2],'Inconsistent depends output metadata'),
        ('depends-output-dtype','Depends',b'',[f4,f4],[([4],7)],'Inconsistent depends output metadata'),
        ('depends-sibling-shape','Depends',b'',[f4,f2,f4],[f4,f4],'Inconsistent depends output metadata'),
        ('depends-sibling-dtype','Depends',b'',[f4,f2,f4],[f4,([2],7)],'Inconsistent depends output metadata'),
        ('arange-input-arity','Arange',struct.pack('<ddd',0,4,1),[f4],[f4],'Invalid additional primitive arity'),
        ('arange-output-arity','Arange',struct.pack('<ddd',0,4,1),[],[f4,f4],'Invalid additional primitive arity'),
        ('arange-zero-step','Arange',struct.pack('<ddd',0,4,0),[],[f4],'Invalid arange state'),
        ('arange-nan-start','Arange',struct.pack('<ddd',float('nan'),4,1),[],[f4],'Invalid arange state'),
        ('arange-inf-stop','Arange',struct.pack('<ddd',0,float('inf'),1),[],[f4],'Invalid arange state'),
        ('arange-inf-step','Arange',struct.pack('<ddd',0,4,float('inf')),[],[f4],'Invalid arange state'),
        ('arange-overflow-length','Arange',struct.pack('<ddd',0,2**31,1),[],[f4],'Invalid arange length'),
        ('arange-negative-overflow-length','Arange',struct.pack('<ddd',0,-1e30,1),[],[([0],10)],'Invalid arange length'),
        ('arange-output-shape','Arange',struct.pack('<ddd',0,4,1),[],[f2],'Inconsistent additional output metadata'),
        ('arange-bool','Arange',struct.pack('<ddd',0,4,1),[],[([4],0)],'Invalid arange dtype'),
        ('arange-next-overflow','Arange',struct.pack('<ddd',1e308,1.1e308,1e308),[],[([1],10)],'Invalid arange next value'),
        ('arange-i8-scalar','Arange',struct.pack('<ddd',127,128,1),[],[([1],5)],'Unrepresentable arange scalar'),
        ('arange-u64-scalar','Arange',struct.pack('<ddd',float(2**64),float(2**64+4096),4096),[],[([1],4)],'Unrepresentable arange scalar'),
        ('arange-unsigned-negative','Arange',struct.pack('<ddd',-1,3,1),[],[([4],3)],'Unrepresentable arange scalar'),
        ('arange-signed-after-last','Arange',struct.pack('<ddd',2**31-2,2**31,1),[],[([2],7)],'Overflowing signed arange progression'),
        ('arange-signed-delta','Arange',struct.pack('<ddd',-2**31,2**31,2**31),[],[([2],7)],'Overflowing signed arange progression'),
        ('arange-f16-scalar','Arange',struct.pack('<ddd',70000,70001,1),[],[([1],9)],'Unrepresentable arange scalar'),
        ('random-arity','RandomBits',vec('i',[4])+struct.pack('<i',4),[],[([4],3)],'Invalid additional primitive arity'),
        ('random-width-zero','RandomBits',vec('i',[4])+struct.pack('<i',0),[([2],3)],[([4],3)],'Invalid random bit width'),
        ('random-width-eight','RandomBits',vec('i',[4])+struct.pack('<i',8),[([2],3)],[([4],3)],'Invalid random bit width'),
        ('random-width-negative','RandomBits',vec('i',[4])+struct.pack('<i',-1),[([2],3)],[([4],3)],'Invalid random bit width'),
        ('random-key-dtype','RandomBits',vec('i',[4])+struct.pack('<i',4),[f2],[([4],3)],'Invalid random key metadata'),
        ('random-key-scalar','RandomBits',vec('i',[4])+struct.pack('<i',4),[([],3)],[([4],3)],'Invalid random key metadata'),
        ('random-key-length','RandomBits',vec('i',[4])+struct.pack('<i',4),[([3],3)],[([4],3)],'Invalid random key metadata'),
        ('random-output-dtype','RandomBits',vec('i',[4])+struct.pack('<i',2),[([2],3)],[([4],3)],'Inconsistent additional output metadata'),
        ('random-output-shape','RandomBits',vec('i',[4])+struct.pack('<i',4),[([2],3)],[([5],3)],'Inconsistent additional output metadata'),
        ('random-state-negative','RandomBits',vec('i',[-1])+struct.pack('<i',4),[([2],3)],[([4],3)],'Invalid or overflowing shape'),
        ('random-batch-prefix','RandomBits',vec('i',[2,4])+struct.pack('<i',4),[([3,2],3)],[([2,4],3)],'Invalid random key batch prefix'),
        ('random-batch-rank','RandomBits',vec('i',[])+struct.pack('<i',4),[([3,2],3)],[([],3)],'Invalid random key batch prefix'),
        ('random-empty-keys-nonempty','RandomBits',vec('i',[1])+struct.pack('<i',4),[([0,2],3)],[([1],3)],'Invalid random key batch prefix'),
        ('masked-arity','MaskedScatter',b'',[([1,4],10),([1,4],0)],[([1,4],10)],'Invalid additional primitive arity'),
        ('masked-destination-scalar','MaskedScatter',b'',[([],10),([],0),([1],10)],[([],10)],'Invalid masked scatter mask metadata'),
        ('masked-mask-dtype','MaskedScatter',b'',[([1,4],10),([1,4],7),([1,2],10)],[([1,4],10)],'Invalid masked scatter mask metadata'),
        ('masked-mask-shape','MaskedScatter',b'',[([2,2],10),([1,4],0),([2,1],10)],[([2,2],10)],'Invalid masked scatter mask metadata'),
        ('masked-source-scalar','MaskedScatter',b'',[([1,4],10),([1,4],0),([],10)],[([1,4],10)],'Invalid masked scatter source metadata'),
        ('masked-source-batch','MaskedScatter',b'',[([2,2],10),([2,2],0),([1,2],10)],[([2,2],10)],'Invalid masked scatter source metadata'),
        ('masked-source-dtype','MaskedScatter',b'',[([1,4],10),([1,4],0),([1,2],7)],[([1,4],10)],'Invalid masked scatter source metadata'),
        ('masked-output-shape','MaskedScatter',b'',[([1,4],10),([1,4],0),([1,2],10)],[([1,3],10)],'Inconsistent additional output metadata'),
        ('masked-output-dtype','MaskedScatter',b'',[([1,4],10),([1,4],0),([1,2],10)],[([1,4],7)],'Inconsistent additional output metadata'),
        ('masked-constant-short','MaskedScatter',b'',[([1,4],10),([1,4],0,b'\1\1\1\1'),([1,2],10)],[([1,4],10)],'Masked scatter source is shorter than mask population'),
        ('masked-per-batch-short','MaskedScatter',b'',[([2,2],10),([2,2],0,b'\1\1\0\0'),([2,1],10)],[([2,2],10)],'Masked scatter source is shorter than mask population'),
        ('masked-empty-source-short','MaskedScatter',b'',[([1,4],10),([1,4],0,b'\0\1\0\0'),([1,0],10)],[([1,4],10)],'Masked scatter source is shorter than mask population'),
        ('masked-invalid-bool','MaskedScatter',b'',[([1,4],10),([1,4],0,b'\0\2\0\0'),([1,4],10)],[([1,4],10)],'Invalid Boolean constant payload'),
        ('slice-update-arity','SliceUpdate',struct.pack('<i',4)+vec('i',[1])+vec('i',[3])+vec('i',[1]),[f4],[f4],'Invalid additional primitive arity'),
        ('slice-update-kind','SliceUpdate',struct.pack('<i',99)+vec('i',[1])+vec('i',[3])+vec('i',[1]),[f4,f2],[f4],'Invalid slice update reduction'),
        ('slice-update-dtype','SliceUpdate',struct.pack('<i',4)+vec('i',[1])+vec('i',[3])+vec('i',[1]),[f4,([2],7)],[f4],'Invalid slice update dtype'),
        ('slice-update-rank','SliceUpdate',struct.pack('<i',4)+vec('i',[])+vec('i',[3])+vec('i',[1]),[f4,f2],[f4],'Invalid slice metadata rank'),
        ('slice-update-zero-stride','SliceUpdate',struct.pack('<i',4)+vec('i',[1])+vec('i',[3])+vec('i',[0]),[f4,f2],[f4],'Invalid slice stride'),
        ('slice-update-min-stride','SliceUpdate',struct.pack('<i',4)+vec('i',[1])+vec('i',[3])+vec('i',[-2**31]),[f4,f2],[f4],'Invalid slice stride'),
        ('slice-update-start','SliceUpdate',struct.pack('<i',4)+vec('i',[-1])+vec('i',[3])+vec('i',[1]),[f4,f2],[f4],'Invalid slice start'),
        ('slice-update-footprint','SliceUpdate',struct.pack('<i',4)+vec('i',[1])+vec('i',[3])+vec('i',[1]),[f4,f4],[f4],'Inconsistent broadcast/reduce/slice output metadata'),
        ('slice-update-output','SliceUpdate',struct.pack('<i',4)+vec('i',[1])+vec('i',[3])+vec('i',[1]),[f4,f2],[f2],'Inconsistent additional output metadata'),
        ('numel-inverted-encoding','NumberOfElements',vec('i',[0])+struct.pack('<B',2)+spec([],7)[-5:],[f4],[([],7)],'Invalid Boolean encoding'),
        ('numel-state-dtype-size','NumberOfElements',vec('i',[0])+struct.pack('<B',0)+struct.pack('<iB',10,8),[f4],[([],10)],'Invalid dtype encoding'),
        ('numel-f16-overflow','NumberOfElements',vec('i',[0])+struct.pack('<B',0)+spec([],9)[-5:],[([65536],10)],[([],9)],'Unrepresentable element count'),
        ('numel-arity','NumberOfElements',vec('i',[0])+struct.pack('<B',0)+spec([],7)[-5:],[],[([],7)],'Invalid additional primitive arity'),
        ('numel-axis','NumberOfElements',vec('i',[1])+struct.pack('<B',0)+spec([],7)[-5:],[f4],[([],7)],'Invalid additional axis'),
        ('numel-negative-axis','NumberOfElements',vec('i',[-1])+struct.pack('<B',0)+spec([],7)[-5:],[f4],[([],7)],'Invalid additional axis'),
        ('numel-scalar-axis','NumberOfElements',vec('i',[0])+struct.pack('<B',0)+spec([],7)[-5:],[([],10)],[([],7)],'Invalid additional axis'),
        ('numel-shape','NumberOfElements',vec('i',[0])+struct.pack('<B',0)+spec([],7)[-5:],[f4],[([1],7)],'Inconsistent additional output metadata'),
        ('numel-output-dtype','NumberOfElements',vec('i',[0])+struct.pack('<B',0)+spec([],7)[-5:],[f4],[([],10)],'Inconsistent additional output metadata'),
        ('numel-i8-overflow','NumberOfElements',vec('i',[0]*4)+struct.pack('<B',0)+spec([],5)[-5:],[f4],[([],5)],'Unrepresentable element count'),
        ('numel-u8-overflow','NumberOfElements',vec('i',[0]*4)+struct.pack('<B',0)+spec([],1)[-5:],[f4],[([],1)],'Unrepresentable element count'),
        ('numel-i64-overflow','NumberOfElements',vec('i',[0]*32)+struct.pack('<B',0)+spec([],8)[-5:],[f4],[([],8)],'Unrepresentable element count'),
        ('numel-u64-overflow','NumberOfElements',vec('i',[0]*32)+struct.pack('<B',0)+spec([],4)[-5:],[f4],[([],4)],'Unrepresentable element count'),
        ('numel-inverse-zero-integer','NumberOfElements',vec('i',[0])+struct.pack('<B',1)+spec([],7)[-5:],[([0],10)],[([],7)],'Unrepresentable element count'),
        ('dynamic-slice-arity','DynamicSlice',vec('i',[0])+vec('i',[2]),[f4],[f2],'Invalid additional primitive arity'),
        ('dynamic-slice-region-rank','DynamicSlice',vec('i',[0])+vec('i',[]),[f4,([1],7)],[f2],'Invalid dynamic region rank'),
        ('dynamic-slice-region-negative','DynamicSlice',vec('i',[0])+vec('i',[-1]),[f4,([1],7)],[f2],'Invalid dynamic region size'),
        ('dynamic-slice-region-high','DynamicSlice',vec('i',[0])+vec('i',[5]),[f4,([1],7)],[f2],'Invalid dynamic region size'),
        ('dynamic-start-float','DynamicSlice',vec('i',[0])+vec('i',[2]),[f4,([1],10)],[f2],'Invalid dynamic start dtype'),
        ('dynamic-start-bool','DynamicSlice',vec('i',[0])+vec('i',[2]),[f4,([1],0)],[f2],'Invalid dynamic start dtype'),
        ('dynamic-start-rank','DynamicSlice',vec('i',[0])+vec('i',[2]),[f4,([1,1],7)],[f2],'Invalid dynamic start shape'),
        ('dynamic-start-count','DynamicSlice',vec('i',[0])+vec('i',[2]),[f4,([2],7)],[f2],'Invalid dynamic start shape'),
        ('dynamic-start-axis','DynamicSlice',vec('i',[1])+vec('i',[2]),[f4,([1],7)],[f2],'Invalid additional axis'),
        ('dynamic-start-negative-axis','DynamicSlice',vec('i',[-1])+vec('i',[2]),[f4,([1],7)],[f2],'Invalid additional axis'),
        ('dynamic-start-duplicate','DynamicSlice',vec('i',[0,0])+vec('i',[1,1]),[([2,2],10),([2],7)],[([1,1],10)],'Duplicate dynamic axis'),
        ('dynamic-slice-output','DynamicSlice',vec('i',[0])+vec('i',[2]),[f4,([1],7)],[f4],'Inconsistent additional output metadata'),
        ('dynamic-update-arity','DynamicSliceUpdate',vec('i',[0]),[f4,([1],7)],[f4],'Invalid additional primitive arity'),
        ('dynamic-update-dtype','DynamicSliceUpdate',vec('i',[0]),[f4,([2],7),([1],7)],[f4],'Invalid dynamic update dtype'),
        ('dynamic-update-rank','DynamicSliceUpdate',vec('i',[0]),[f4,([1,2],10),([1],7)],[f4],'Invalid dynamic region rank'),
        ('dynamic-update-size','DynamicSliceUpdate',vec('i',[0]),[f4,([5],10),([1],7)],[f4],'Invalid dynamic region size'),
        ('dynamic-update-output','DynamicSliceUpdate',vec('i',[0]),[f4,f2,([1],7)],[f2],'Inconsistent additional output metadata'),
        ('pad-arity','Pad',vec('i',[0])+vec('i',[1])+vec('i',[1]),[f4],[([6],10)],'Invalid additional primitive arity'),
        ('pad-length','Pad',vec('i',[0])+vec('i',[])+vec('i',[1]),[f4,([],10)],[([6],10)],'Invalid pad state lengths'),
        ('pad-axis','Pad',vec('i',[1])+vec('i',[1])+vec('i',[1]),[f4,([],10)],[([6],10)],'Invalid pad axis'),
        ('pad-negative-axis','Pad',vec('i',[-2])+vec('i',[1])+vec('i',[1]),[f4,([],10)],[([6],10)],'Invalid pad axis'),
        ('pad-low','Pad',vec('i',[0])+vec('i',[-1])+vec('i',[1]),[f4,([],10)],[f4],'Negative pad width'),
        ('pad-high','Pad',vec('i',[0])+vec('i',[1])+vec('i',[-1]),[f4,([],10)],[f4],'Negative pad width'),
        ('pad-value-size','Pad',vec('i',[0])+vec('i',[1])+vec('i',[1]),[f4,f2],[([6],10)],'Invalid pad value metadata'),
        ('pad-value-dtype','Pad',vec('i',[0])+vec('i',[1])+vec('i',[1]),[f4,([],7)],[([6],10)],'Invalid pad value metadata'),
        ('pad-overflow','Pad',vec('i',[0])+vec('i',[2**31-1])+vec('i',[1]),[f4,([],10)],[f4],'Overflowing padded dimension'),
        ('pad-output','Pad',vec('i',[0])+vec('i',[1])+vec('i',[1]),[f4,([],10)],[f4],'Inconsistent additional output metadata'),
        ('shape-squeeze-high','Squeeze',vec('i',[1]),[f4],[f4],'Invalid additional axis'),
        ('shape-squeeze-nonsingleton','Squeeze',vec('i',[0]),[f4],[([],10)],'Invalid squeeze axes'),
        ('shape-expand-high','ExpandDims',vec('i',[2]),[f4],[([1,4],10)],'Invalid expand axes'),
        ('shape-expand-duplicate','ExpandDims',vec('i',[0,0]),[f4],[([1,1,4],10)],'Invalid expand axes'),
        ('shape-flatten-axis','Flatten',struct.pack('<ii',0,2),[([2,2],10)],[f4],'Invalid additional axis'),
        ('shape-flatten-order','Flatten',struct.pack('<ii',1,0),[([2,2],10)],[f4],'Invalid flatten axes'),
        ('shape-flatten-overflow','Flatten',struct.pack('<ii',0,1),[([65536,65536],10)],[f4],'Overflowing flatten dimension'),
        ('shape-unflatten-empty','Unflatten',struct.pack('<i',0)+vec('i',[]),[f4],[f4],'Empty unflatten shape'),
        ('shape-unflatten-size','Unflatten',struct.pack('<i',0)+vec('i',[2,3]),[f4],[([2,3],10)],'Invalid unflatten size'),
        ('math-exp-arity','Exp',b'',[],[f4],'Invalid additional primitive arity'),
        ('math-exp-integer','Exp',b'',[([4],7)],[f4],'Invalid floating unary dtype'),
        ('math-exp-output','Exp',b'',[f4],[f2],'Inconsistent additional output metadata'),
        ('math-real-input','Real',b'',[f4],[f4],'Invalid complex projection dtype'),
        ('math-log-base','Log',struct.pack('<i',99),[f4],[f4],'Invalid logarithm base'),
        ('math-logical-dtype','LogicalNot',b'',[f4],[([4],0)],'Invalid logical unary dtype'),
        ('matrix-arity','Matmul',b'',[f4],[f4],'Invalid additional primitive arity'),
        ('matrix-rank','Matmul',b'',[f4,f4],[f4],'Invalid matrix input metadata'),
        ('matrix-k','Matmul',b'',[([2,3],10),([2,2],10)],[([2,2],10)],'Invalid matrix input metadata'),
        ('matrix-batch','Matmul',b'',[([2,2,2],10),([3,2,2],10)],[([2,2,2],10)],'Invalid matrix batch dimensions'),
        ('matrix-dtype','Matmul',b'',[([2,2],10),([2,2],7)],[([2,2],10)],'Invalid matrix input metadata'),
        ('matrix-output','Matmul',b'',[([2,2],10),([2,2],10)],[([2,3],10)],'Inconsistent additional output metadata'),
        ('matrix-addmm-accumulator','AddMM',struct.pack('<ff',1,1),[([2,2],10),([2,2],10),f4],[([2,2],10)],'Invalid addmm accumulator metadata'),
        ('axis-sort-scalar','Sort',struct.pack('<i',0),[([],10)],[([],10)],'Invalid additional axis'),
        ('axis-sort-high','Sort',struct.pack('<i',1),[f4],[f4],'Invalid additional axis'),
        ('axis-sort-output','Sort',struct.pack('<i',0),[f4],[f2],'Inconsistent additional output metadata'),
        ('axis-argsort-dtype','ArgSort',struct.pack('<i',0),[f4],[f4],'Inconsistent additional output metadata'),
        ('axis-partition-kth','Partition',struct.pack('<ii',4,0),[f4],[f4],'Invalid partition kth'),
        ('axis-argpartition-axis','ArgPartition',struct.pack('<ii',0,-1),[f4],[([4],3)],'Invalid additional axis'),
        ('axis-argreduce-kind','ArgReduce',struct.pack('<ii',99,0),[f4],[([1],3)],'Invalid arg reduction state'),
        ('axis-argreduce-empty','ArgReduce',struct.pack('<ii',0,0),[([0],10)],[([1],3)],'Invalid arg reduction state'),
        ('axis-argreduce-output','ArgReduce',struct.pack('<ii',0,0),[f4],[([2],3)],'Inconsistent additional output metadata'),
        ('axis-scan-kind','Scan',struct.pack('<iiBB',99,0,0,1),[f4],[f4],'Invalid scan kind'),
        ('axis-scan-axis','Scan',struct.pack('<iiBB',2,1,0,1),[f4],[f4],'Invalid additional axis'),
        ('axis-scan-log-integer','Scan',struct.pack('<iiBB',4,0,0,1),[([4],7)],[([4],7)],'Invalid logarithmic scan dtype'),
        ('axis-scan-bool-output','Scan',struct.pack('<iiBB',2,0,0,1),[([4],0)],[([4],0)],'Inconsistent additional output metadata'),
        ('axis-softmax-scalar','Softmax',b'\0',[([],10)],[([],10)],'Invalid softmax input metadata'),
        ('axis-softmax-integer','Softmax',b'\0',[([4],7)],[([4],7)],'Invalid softmax input metadata'),
        ('axis-searchsorted-rank','SearchSorted',b'\0',[([2,2],10),f4],[([4],3)],'Invalid searchsorted input metadata'),
        ('axis-searchsorted-dtype','SearchSorted',b'\0',[f4,([4],7)],[([4],3)],'Invalid searchsorted input metadata'),
        ('full-shape','Full',b'',[f4],[f2],'Inconsistent additional output metadata'),
        ('valid-broadcast-dependencies','Broadcast',vec('i',[4]),[f4,f4],[f4],'OK'),
        ('layout-concat-overflow','Concatenate',struct.pack('<i',0),[([2**31-1],10),([1],10)],[f4],'Overflowing concatenate dimension'),
        ('select-arity','Select',b'',[f4,f4],[f4],'Invalid select arity'),
        ('select-condition','Select',b'',[f4,f4,f4],[f4],'Invalid select input metadata'),
        ('select-broadcast','Select',b'',[([1],0),f4,f4],[f4],'Invalid select input metadata'),
        ('select-branch-dtype','Select',b'',[([4],0),f4,([4],7)],[f4],'Invalid select input metadata'),
        ('select-output','Select',b'',[([4],0),f4,f4],[f2],'Inconsistent select output metadata'),
        ('indexed-gather-arity','Gather',vec('i',[0])+vec('i',[1]),[f4],[f4],'Invalid indexed primitive arity'),
        ('indexed-gather-axis-negative','Gather',vec('i',[-1])+vec('i',[1]),[f4,i2],[f4],'Invalid indexed axis'),
        ('indexed-gather-axis-high','Gather',vec('i',[1])+vec('i',[1]),[f4,i2],[f4],'Invalid indexed axis'),
        ('indexed-gather-duplicate','Gather',vec('i',[0,0])+vec('i',[1,1]),[([2,2],10),i2,i2],[f4],'Duplicate indexed axis'),
        ('indexed-gather-float-index','Gather',vec('i',[0])+vec('i',[1]),[f4,f2],[f4],'Invalid index dtype'),
        ('indexed-gather-bool-index','Gather',vec('i',[0])+vec('i',[1]),[f4,([2],0)],[f4],'Invalid index dtype'),
        ('indexed-gather-index-shape','Gather',vec('i',[0,1])+vec('i',[1,1]),[([2,2],10),i2,([1],3)],[f4],'Inconsistent index metadata'),
        ('indexed-gather-slice-rank','Gather',vec('i',[0])+vec('i',[]),[f4,i2],[f4],'Invalid gather slice rank'),
        ('indexed-gather-slice-negative','Gather',vec('i',[0])+vec('i',[-1]),[f4,i2],[f4],'Invalid gather slice size'),
        ('indexed-gather-slice-high','Gather',vec('i',[0])+vec('i',[5]),[f4,i2],[f4],'Invalid gather slice size'),
        ('indexed-gather-output','Gather',vec('i',[0])+vec('i',[1]),[f4,i2],[f4],'Inconsistent indexed output metadata'),
        ('indexed-axis-arity','GatherAxis',struct.pack('<i',0),[f4],[f4],'Invalid indexed primitive arity'),
        ('indexed-axis-invalid','GatherAxis',struct.pack('<i',1),[f4,i2],[f2],'Invalid indexed axis'),
        ('indexed-axis-rank','GatherAxis',struct.pack('<i',0),[f4,([1,2],3)],[f4],'Invalid axis index shape'),
        ('indexed-axis-broadcast','GatherAxis',struct.pack('<i',1),[([2,2],10),([1,2],3)],[f4],'Invalid axis index shape'),
        ('indexed-axis-empty','GatherAxis',struct.pack('<i',0),[([0],10),i2],[f2],'Empty indexed dimension'),
        ('indexed-axis-dtype','GatherAxis',struct.pack('<i',0),[f4,f2],[f2],'Invalid index dtype'),
        ('indexed-scatter-kind','Scatter',struct.pack('<i',99)+vec('i',[0]),[f4,i2,([2,1],10)],[f4],'Invalid scatter reduction'),
        ('indexed-scatter-update-rank','Scatter',struct.pack('<i',4)+vec('i',[0]),[f4,i2,f2],[f4],'Invalid scatter update metadata'),
        ('indexed-scatter-update-prefix','Scatter',struct.pack('<i',4)+vec('i',[0]),[f4,i2,([3,1],10)],[f4],'Invalid scatter update metadata'),
        ('indexed-scatter-update-size','Scatter',struct.pack('<i',4)+vec('i',[0]),[f4,i2,([2,5],10)],[f4],'Invalid scatter update metadata'),
        ('indexed-scatter-update-dtype','Scatter',struct.pack('<i',4)+vec('i',[0]),[f4,i2,([2,1],3)],[f4],'Invalid scatter update metadata'),
        ('indexed-scatter-axis-kind','ScatterAxis',struct.pack('<ii',99,0),[f4,i2,f2],[f4],'Invalid scatter reduction'),
        ('indexed-scatter-axis-update','ScatterAxis',struct.pack('<ii',1,0),[f4,i2,f4],[f4],'Invalid scatter update metadata'),
        ('layout-strided-rank','AsStrided',vec('i',[4])+vec('q',[])+struct.pack('<Q',0),[f4],[f4],'Invalid strided rank'),
        ('layout-strided-high','AsStrided',vec('i',[4])+vec('q',[2])+struct.pack('<Q',0),[f4],[f4],'Strided view outside input'),
        ('layout-strided-low','AsStrided',vec('i',[4])+vec('q',[-1])+struct.pack('<Q',0),[f4],[f4],'Strided view outside input'),
        ('layout-strided-offset','AsStrided',vec('i',[4])+vec('q',[1])+struct.pack('<Q',2**64-1),[f4],[f4],'Strided view outside input'),
        ('layout-strided-overflow','AsStrided',vec('i',[4])+vec('q',[2**63-1])+struct.pack('<Q',0),[f4],[f4],'Overflowing strided span'),
        ('layout-strided-density','AsStrided',vec('i',[2**31-1,2**31-1,3])+vec('q',[1,1,1])+struct.pack('<Q',0),[([4],0)],[([4],0)],'Overflowing strided density'),
        ('layout-strided-empty-overflow','AsStrided',vec('i',[0])+vec('q',[-2**63])+struct.pack('<Q',0),[f4],[([0],10)],'Overflowing strided span'),
        ('layout-strided-output','AsStrided',vec('i',[2])+vec('q',[1])+struct.pack('<Q',0),[f4],[f4],'Inconsistent layout output metadata'),
        ('layout-concat-axis','Concatenate',struct.pack('<i',1),[f4,f4],[f4],'Invalid layout axis'),
        ('layout-concat-dtype','Concatenate',struct.pack('<i',0),[f4,([4],3)],[f4],'Invalid concatenate input metadata'),
        ('layout-concat-rank','Concatenate',struct.pack('<i',0),[f4,([2,2],10)],[f4],'Invalid concatenate input metadata'),
        ('layout-concat-shape','Concatenate',struct.pack('<i',0),[([2,2],10),([2,3],10)],[f4],'Invalid concatenate input metadata'),
        ('layout-concat-output','Concatenate',struct.pack('<i',0),[f4,f4],[f4],'Inconsistent layout output metadata'),
        ('layout-split-axis','Split',vec('i',[2])+struct.pack('<i',1),[f4],[f2,f2],'Invalid layout axis'),
        ('layout-split-order','Split',vec('i',[3,1])+struct.pack('<i',0),[f4],[f2,f2],'Invalid split indices'),
        ('layout-split-high','Split',vec('i',[5])+struct.pack('<i',0),[f4],[f2,f2],'Invalid split indices'),
        ('layout-split-output','Split',vec('i',[1])+struct.pack('<i',0),[f4],[f2,f2],'Inconsistent layout output metadata'),
    ]:
        graph(name,primitive,state,ins,outs,error)
    for name,primitive,state,index,outputs,error in [
        ('indexed-constant-positive','Gather',vec('i',[0])+vec('i',[1]),([2],7,struct.pack('<ii',0,4)),[([2,1],10)],'Constant index outside source slice bounds'),
        ('indexed-constant-negative','Gather',vec('i',[0])+vec('i',[1]),([2],7,struct.pack('<ii',-5,0)),[([2,1],10)],'Constant index outside source slice bounds'),
        ('indexed-constant-slice-crossing','Gather',vec('i',[0])+vec('i',[2]),([2],7,struct.pack('<ii',-1,0)),[([2,2],10)],'Constant index outside source slice bounds'),
        ('indexed-constant-u64','GatherAxis',struct.pack('<i',0),([1],4,struct.pack('<Q',2**64-1)),[([1],10)],'Constant index outside source slice bounds'),
        ('indexed-constant-i64','GatherAxis',struct.pack('<i',0),([1],8,struct.pack('<q',-2**63)),[([1],10)],'Constant index outside source slice bounds'),
        ('valid-indexed-constant-negative','Gather',vec('i',[0])+vec('i',[1]),([2],7,struct.pack('<ii',-4,-1)),[([2,1],10)],'OK'),
        ('valid-indexed-constant-mixed','Gather',vec('i',[0])+vec('i',[1]),([2],7,struct.pack('<ii',-1,0)),[([2,1],10)],'OK'),
    ]:
        graph(name,primitive,state,[f4,index],outputs,error)
    for name,primitive,state,ins in [
        ('indexed-scatter-constant-bounds','Scatter',struct.pack('<i',4)+vec('i',[0]),[f4,([1],7,struct.pack('<i',4)),([1,1],10)]),
        ('indexed-scatter-axis-constant-bounds','ScatterAxis',struct.pack('<ii',1,0),[f4,([1],7,struct.pack('<i',-5)),([1],10)]),
    ]:
        graph(name,primitive,state,ins,[f4],'Constant index outside source slice bounds')
    for name,shape,axes,inverted,dtype,expected in [
        ('valid-numel-repeated',[4],[0,0],False,7,'OK'),
        ('valid-numel-inverse',[4],[0],True,10,'OK'),
        ('valid-numel-i8',[4],[0,0,0],False,5,'OK'),
        ('valid-numel-f16',[4],[0],False,9,'OK'),
        ('valid-numel-scalar',[],[],False,7,'OK'),
        ('valid-numel-empty-axes',[4],[],False,7,'OK'),
        ('valid-numel-inverse-zero',[0],[0],True,10,'OK'),
        ('valid-numel-inverse-zero-bool',[0],[0],True,0,'OK'),
    ]:
        graph(name,'NumberOfElements',vec('i',axes)+struct.pack('<B',inverted)+spec([],dtype)[-5:],[(shape,10)],[([],dtype)],expected)
    graph('valid-pad-repeated-negative','Pad',vec('i',[-1,0])+vec('i',[1,2])+vec('i',[0,1]),
          [f4,([],10,struct.pack('<f',9))],[([8],10)],'OK')
    for dtype,kind,values in [(5,'b',[-1]),(6,'h',[-1]),(7,'i',[-1]),(8,'q',[-1]),(8,'q',[-2**63]),(8,'q',[2**63-1]),
                               (1,'B',[255]),(2,'H',[65535]),(3,'I',[2**32-1]),(4,'Q',[2**64-1]),(7,'i',[3])]:
        start=([1],dtype,struct.pack('<'+kind,values[0]))
        graph('dynamic-slice-constant-'+kind+'-'+str(values[0]),'DynamicSlice',vec('i',[0])+vec('i',[2]),
              [f4,start],[f2],'Dynamic start outside source region bounds')
        graph('dynamic-update-constant-'+kind+'-'+str(values[0]),'DynamicSliceUpdate',vec('i',[0]),
              [f4,f2,start],[f4],'Dynamic start outside source region bounds')
    graph('dynamic-per-axis-constant','DynamicSlice',vec('i',[1,0])+vec('i',[1,2]),
          [([1,4],10),([2],7,struct.pack('<ii',1,1))],[([1,2],10)],'Dynamic start outside source region bounds')
    graph('valid-masked-empty-source','MaskedScatter',b'',
          [([1,4],10),([1,4],0,b'\0'*4),([1,0],10,b'')],[([1,4],10)],'OK')
    graph('valid-masked-empty-batch','MaskedScatter',b'',
          [([0,2],10),([0,2],0,b''),([0,1],10,b'')],[([0,2],10)],'OK')
    graph('valid-random-short-tail','RandomBits',vec('i',[1])+struct.pack('<i',1),[([2],3)],[([1],1)],'OK')
    manifest[-1]['expected'] = '[checked_import] unsupported state: unaligned Metal random tail'
    graph('axis-softmax-empty','Softmax',b'\0',[([0],10)],[([0],10)],'Empty CPU softmax axis')
    # Metal explicitly supports empty softmax; the CPU evaluator divides by zero.
    manifest[-1]['expected'] = 'OK'
    graph('logsumexp-scalar','LogSumExp',b'',[([],10)],[([1],10)],'Invalid LogSumExp input shape')
    graph('logsumexp-empty-axis','LogSumExp',b'',[([2,0],10)],[([2,1],10)],'Invalid LogSumExp input shape')
    graph('logsumexp-int32','LogSumExp',b'',[([4],7)],[([1],7)],'Invalid LogSumExp dtype')
    graph('logsumexp-complex','LogSumExp',b'',[([4],13)],[([1],13)],'Invalid LogSumExp dtype')
    graph('logsumexp-bad-shape','LogSumExp',b'',[([2,2],10)],[([2,2],10)],'Inconsistent additional output metadata')
    graph('cholesky-nonsquare','Cholesky',b'\0',[([2,3],10)],[([2,3],10)],'Invalid square matrix input shape')
    graph('cholesky-f16','Cholesky',b'\0',[([2,2],9)],[([2,2],9)],'Invalid square matrix dtype')
    graph('inverse-1d','Inverse',b'\0\0',[([4],10)],[([4],10)],'Invalid square matrix input shape')
    graph('qrf-1d','QRF',b'',[([4],10)],[([4],10),([4],10)],'Invalid QRF input shape')
    graph('svd-empty','SVD',b'\0',[([0,2],10)],[([0],10)],'Invalid SVD input shape')
    graph('eig-int32','Eig',b'\0',[([2,2],7)],[([2],13)],'Invalid Eig dtype')
    graph('eigh-bad-uplo','Eigh',struct.pack('<Q',1)+b'X\0',[([2,2],10)],[([2],10)],'Invalid Eigh uplo')
    graph('rmsnorm-scalar','RMSNorm',struct.pack('<f',1e-5),[([],10),([4],10)],[([],10)],'Invalid RMSNorm input metadata')
    graph('layernorm-bad-bias','LayerNorm',struct.pack('<f',1e-5),[([2,4],10),([4],10),([3],10)],[([2,4],10)],'Invalid LayerNorm bias shape')
    graph('rope-odd-dims','RoPE',struct.pack('<iBffB',3,0,10000.0,1.0,1),[([1,1,2,4],10),([],7)],[([1,1,2,4],10)],'Invalid RoPE dims')
    graph('sdpa-bad-heads','ScaledDotProductAttention',struct.pack('<fBBiBB',0.5,1,0,-1,0,0),[([1,3,2,4],10),([1,2,2,4],10),([1,2,2,4],10)],[([1,3,2,4],10)],'Incompatible ScaledDotProductAttention QKV shapes')
    graph('quantize-bad-bits','Quantize',struct.pack('<iiiB',32,7,0,0),[([2,32],10)],[([2,7],3),([2,1],10),([2,1],10)],'Invalid Quantize parameters')
    graph('qmm-bad-w-dtype','QuantizedMatmul',struct.pack('<iiiB',32,4,0,1),[([2,32],10),([4,32],10),([4,1],10),([4,1],10)],[([2,4],10)],'Invalid QuantizedMatmul input metadata')
    graph('gathermm-bad-k','GatherMM',b'\0\0',[([2,3],10),([4,5],10),([1],3),([1],3)],[([1,2,5],10)],'Invalid GatherMM operand metadata')
    graph('gatherqmm-bad-idx','GatherQMM',struct.pack('<iiiBBB',32,4,0,1,0,0),[([2,32],10),([1,4,4],3),([1,4,1],10),([1,4,1],10),([1],10),([1],10)],[([1,2,4],10)],'Invalid GatherQMM index metadata')
    graph('blockmm-bad-block','BlockMaskedMM',struct.pack('<i',0),[([2,4],10),([4,3],10)],[([2,3],10)],'Invalid BlockMaskedMM block_size')
    # Checked-only policy fixtures deliberately omit primitive state: rejection
    # must happen at the name, before any constructor/state parser can run.
    checked_rows = []
    policy = root/'crates/mlx-ffi/native/import_policy.tsv'
    for line in policy.read_text().splitlines():
        if line.startswith('#'): continue
        primitive, status = line.split('\t')
        if status != 'reject': continue
        start = len(manifest)
        graph('checked-reject-'+primitive,primitive,b'',[f4],[f4],
              '[checked_import] unsupported primitive: '+primitive)
        checked_rows.extend(manifest[start:])
        del manifest[start:]
    for name,primitive,state,ins,outs,error in [
        ('checked-bool-payload','Select',b'',[([4],0,b'\0\1\2\0'),f4,f4],[f4],'Invalid Boolean constant payload'),
        ('checked-integer-divmod','DivMod',b'',[([4],7),([4],7)],[([4],7),([4],7)],'[checked_import] unsupported state: integral division or remainder'),
    ]:
        start = len(manifest)
        graph(name,primitive,state,ins,outs,error)
        checked_rows.extend(manifest[start:]); del manifest[start:]
    (args.output/'checked-manifest.tsv').write_text(''.join(row['name']+'\t'+row['expected']+'\n' for row in checked_rows))
    save('graph-trailing-data',data+b'\0','Trailing serialized data')
    version=bytearray(data); version[fields['version_length']+8:fields['version_length']+14]=b'0.32.4'
    save('graph-version',version,'Unsupported serialized MLX version')
    mutate('duplicate-tape','node_1_id','Q',input_id,'Duplicate tape identity')
    input_spec = data[fields['input_0_shape_count']:fields['output_ids_count']]
    duplicate_inputs = struct.pack('<QQQ',2,input_id,input_id) + struct.pack('<Q',2) + input_spec*2
    save('duplicate-input',data[:fields['input_ids_count']]+duplicate_inputs+data[fields['output_ids_count']:],'Duplicate input identity')
    shape, dtype = struct.pack('<Qi', 1, 4), struct.pack('<iB', 10, 4)
    for name, ids, shapes, types in [
        ('sibling-ids',[primary],[shape,shape],[dtype,dtype]),
        ('sibling-shapes',[primary,primary+1],[shape],[dtype,dtype]),
        ('sibling-types',[primary,primary+1],[shape,shape],[dtype]),
        ('sibling-duplicate',[primary,primary],[shape,shape],[dtype,dtype]),
        ('sibling-missing-primary',[primary+1,primary+2],[shape,shape],[dtype,dtype]),
    ]:
        suffix = struct.pack('<QQ', 1, len(ids)) + b''.join(struct.pack('<Q', i) for i in ids)
        suffix += struct.pack('<Q', len(shapes)) + b''.join(shapes)
        suffix += struct.pack('<Q', len(types)) + b''.join(types)
        save(name, data[:fields['node_1_siblings']] + suffix, 'Inconsistent sibling metadata')
    suffix = struct.pack('<QQQQ',1,2,primary,input_id) + struct.pack('<Q',2) + shape*2 + struct.pack('<Q',2) + dtype*2
    save('sibling-input-collision',data[:fields['node_1_siblings']]+suffix,'Sibling identity collides')
    save('valid', data, 'OK')
    mutate('valid-large-stream','node_1_stream','i',2**31-1,'OK')
    for index, path in enumerate(args.additional_valid):
        contents = path.read_bytes()
        for length in range(len(contents)):
            save(f'additional-{index}-truncated-{length}', contents[:length], 'ERROR')
        save(f'valid-additional-{index}', contents, 'OK')
    (args.output/'manifest.tsv').write_text(''.join(row['name']+'\t'+row['expected']+'\n' for row in manifest))
    (args.output/'manifest.json').write_text(json.dumps({'input_sha256':hashlib.sha256(data).hexdigest(),'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'cases':manifest,'checked_cases':checked_rows,'policy_sha256':hashlib.sha256(policy.read_bytes()).hexdigest()},indent=2)+'\n')
    print(json.dumps({'cases':len(manifest),'checked_cases':len(checked_rows),'output':str(args.output)}))


if __name__ == '__main__':
    main()
