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
    (args.output/'manifest.json').write_text(json.dumps({'input_sha256':hashlib.sha256(data).hexdigest(),'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'cases':manifest},indent=2)+'\n')
    print(json.dumps({'cases':len(manifest),'output':str(args.output)}))


if __name__ == '__main__':
    main()
