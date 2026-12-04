#!/usr/bin/env python3
"""Independent pinned-MLX replay of original BlockAttentionResidual operands.

Reference operands come from an original-module capture and frozen checkpoint,
never from candidate Rust numerical intermediates. Optional maintained-operator
replay is a separately labeled diagnostic, not a replacement original oracle.
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
import struct
from pathlib import Path

CHECKPOINT_SHA = '557ed18418c4fc839bb855f4d54ed7b660dac37a2e1229ae45e4959a9ff5f2d9'
ARCHITECTURE_SHA = '6c2ea1859c77b8f255facaaa1ede45dc9d77ab4573a0fcc89c96f8b033eaddb5'
MAPPING_SHA = 'ef3df91dd3774525fa58bce43e5164331121d897dedfa4eff297de28915e1e1d'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def f32_bytes(values):
    return struct.pack('<' + 'f' * len(values), *values)


def tensor_record(record):
    shape, dtype, values = record['shape'], record['dtype'], record['values']
    if dtype not in ('torch.float32', 'torch.bfloat16', 'Float32'):
        raise ValueError(f'unsupported captured dtype: {dtype}')
    if math.prod(shape) != len(values) or not all(math.isfinite(v) for v in values):
        raise ValueError('malformed/nonfinite captured tensor')
    if dtype == 'torch.bfloat16':
        for value in values:
            if struct.unpack('<I', struct.pack('<f', value))[0] & 0xFFFF:
                raise ValueError('captured BF16 value is not exactly BF16-representable')
    return shape, values


def checkpoint_query(checkpoint, mapping_path, target, width):
    if sha(checkpoint) != CHECKPOINT_SHA or sha(mapping_path) != MAPPING_SHA:
        raise ValueError('frozen checkpoint or independent name mapping changed')
    mappings = json.loads(mapping_path.read_text())['mappings']
    matched = [entry for entry in mappings if entry['target'] == target]
    if len(matched) != 1:
        raise ValueError('query mapping must select exactly one original tensor')
    source = matched[0]['source']
    data = checkpoint.read_bytes()
    header_size = struct.unpack('<Q', data[:8])[0]
    header = json.loads(data[8:8 + header_size])
    item = header[source]
    if item['dtype'] != 'F32' or math.prod(item['shape']) % width:
        raise ValueError('query checkpoint metadata must be F32 hidden-size rows')
    start, end = item['data_offsets']
    payload = data[8 + header_size + start:8 + header_size + end]
    if len(payload) != math.prod(item['shape']) * 4:
        raise ValueError('query checkpoint byte extent mismatch')
    values = list(struct.unpack('<' + 'f' * (len(payload) // 4), payload))
    return values, dict(source=source, target=target, storage_shape=item['shape'],
        canonical_shape=[len(values) // width, width], dtype='F32',
        payload_sha256=hashlib.sha256(payload).hexdigest())


def differences(actual, expected):
    if len(actual) != len(expected):
        raise ValueError('comparison element count differs')
    absolute = [abs(a - e) for a, e in zip(actual, expected)]
    relative = [a / max(abs(e), 1e-20) for a, e in zip(absolute, expected)]
    return dict(values=len(actual), differing_values=sum(a != e for a, e in zip(actual, expected)),
        max_absolute=max(absolute, default=0.), max_pointwise_relative=max(relative, default=0.))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original-trace', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--original-source', type=Path, required=True)
    parser.add_argument('--name-mapping', type=Path)
    parser.add_argument('--rust-trace', type=Path, required=True,
                        help='Validation only; reference arithmetic never consumes candidate states/queries')
    parser.add_argument('--physical-layer', type=int, default=16)
    parser.add_argument('--visit', type=int, default=2)
    parser.add_argument('--component', choices=('attention_input', 'mlp_input'), default='attention_input')
    parser.add_argument('--backend', choices=('cpu', 'metal', 'both'), default='both')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.output.exists() or args.output.resolve().is_relative_to(root):
        raise ValueError('output must be a new directory outside checkout')
    if sha(args.original_source) != ARCHITECTURE_SHA:
        raise ValueError('original architecture source differs from pinned contract')
    source_text = args.original_source.read_text()
    for expression in ('stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()',
                       'hidden_states.square().mean(-1, keepdim=True)',
                       'scaling=hidden_size**-0.5'):
        if expression not in source_text:
            raise ValueError('review pinned original retrieval equations')
    provenance = json.loads((args.original_trace.parent / 'provenance.json').read_text())
    if provenance['architecture_sha256'] != ARCHITECTURE_SHA or provenance['checkpoint_sha256'] != CHECKPOINT_SHA:
        raise ValueError('original capture provenance does not match frozen identities')
    if provenance['sequence_components_sha256'] != sha(args.original_trace):
        raise ValueError('original component capture digest changed')
    original = json.loads(args.original_trace.read_text())
    if original['architecture_sha256'] != ARCHITECTURE_SHA or original['physical_layer'] != args.physical_layer:
        raise ValueError('wrong original component capture')
    prompt = next(chunk for chunk in original['chunks'] if chunk['phase'] == 'prompt' and chunk['start'] == 0)
    name = f'model.layers.{args.physical_layer}.{args.component}'
    capture = prompt['components'][name][args.visit]
    block_shape, blocks = tensor_record(capture['inputs'][0])
    partial_shape, partial = tensor_record(capture['inputs'][1])
    if len(block_shape) != 4 or block_shape[0] != 1 or len(partial_shape) != 3 or partial_shape[0] != 1:
        raise ValueError('original raw states must have batch1 and explicit sequence/state/hidden axes')
    _, length, block_count, width = block_shape
    if partial_shape != [1, length, width] or length != 8 or width != 32 or block_count != 3:
        raise ValueError('expected independently captured full8/physical16visit2 raw geometry [1,8,3,32]+[1,8,32]')
    states = []
    for token in range(length):
        states.extend(blocks[token * block_count * width:(token + 1) * block_count * width])
        states.extend(partial[token * width:(token + 1) * width])
    checkpoint = args.checkpoint or args.original_trace.parent / 'model-00001-of-00001.safetensors'
    mapping = args.name_mapping or root / 'crates/families/inkling/tests/fixtures/original-names.json'
    query, query_identity = checkpoint_query(checkpoint, mapping,
        f'model.language_model.layers.{args.physical_layer}.{args.component}.query', width)
    queries = len(query) // width
    # Prove that the candidate capture used these independently decoded query
    # bytes before looking at its outputs. Candidate queries never feed replay.
    rust = json.loads(args.rust_trace.read_text())
    captured = rust['full']['components']
    native_prefix = name + '.retrieval.'
    native_query = captured[native_prefix + 'queries'][args.visit]
    query_shape, native_values = tensor_record(native_query)
    if native_query['dtype'] != 'Float32' or query_shape != [queries, width]:
        raise ValueError('Rust query metadata differs from independently decoded checkpoint rows')
    if f32_bytes(native_values) != f32_bytes(query):
        raise ValueError('Rust query bytes differ from independently decoded checkpoint')
    native_raw = captured[native_prefix + 'raw_states'][args.visit]
    native_raw_shape, native_raw_values = tensor_record(native_raw)
    if native_raw_shape != [length, block_count + 1, width]:
        raise ValueError('Rust raw-state shape differs from original canonical geometry')
    original_outputs = capture['output']
    if len(original_outputs) != queries:
        raise ValueError('original retrieval query/output count differs')
    output_rows = []
    for value in original_outputs:
        output_shape, output_values = tensor_record(value)
        if output_shape != [1, length, width]:
            raise ValueError('original retrieved output geometry differs')
        output_rows.append(output_values)
    expected_output = []
    for token in range(length):
        for query_index in range(queries):
            expected_output.extend(output_rows[query_index][token * width:(token + 1) * width])
    import mlx.core as mx
    version = importlib.metadata.version('mlx')
    if version != '0.32.5' or mx.__version__ != version:
        raise ValueError('independent replay requires distribution/native MLX0.32.5')
    args.output.mkdir(parents=True)
    files = {}
    summary = []
    for backend, device in [('cpu', mx.cpu), ('metal', mx.gpu)]:
        if args.backend != 'both' and args.backend != backend:
            continue
        if backend == 'metal' and not mx.metal.is_available():
            raise RuntimeError('explicit Metal reference backend unavailable')
        with mx.stream(mx.new_stream(device)):
            for chunk_size in (8, 1, 2, 3, 5):
                mode = 'full8' if chunk_size == 8 else 'incremental1' if chunk_size == 1 else f'chunk{chunk_size}'
                for variant in ('original-rsqrt', 'maintained-reciprocal-sqrt'):
                    stages = {key: [] for key in ('raw_states', 'mean_square', 'inverse_rms', 'normalized_states',
                        'unscaled_logits', 'scaled_logits', 'probabilities', 'weighted_output')}
                    shapes = {}
                    for start in range(0, length, chunk_size):
                        stop = min(start + chunk_size, length)
                        raw = mx.array(states[start * (block_count + 1) * width:stop * (block_count + 1) * width],
                            dtype=mx.float32).reshape(stop - start, block_count + 1, width)
                        q = mx.array(query, dtype=mx.float32).reshape(queries, width)
                        variance = mx.mean(mx.square(raw), axis=-1, keepdims=True)
                        inverse = mx.rsqrt(variance + 1e-6) if variant == 'original-rsqrt' else 1.0 / mx.sqrt(variance + 1e-6)
                        normalized = raw * inverse
                        unscaled = q @ mx.swapaxes(normalized, -2, -1)
                        scaled = unscaled * (width ** -0.5)
                        probabilities = mx.softmax(scaled, axis=-1, precise=True)
                        weighted = probabilities @ normalized
                        current = dict(raw_states=raw, mean_square=variance, inverse_rms=inverse,
                            normalized_states=normalized, unscaled_logits=unscaled, scaled_logits=scaled,
                            probabilities=probabilities, weighted_output=weighted)
                        mx.eval(*current.values())
                        for key, value in current.items():
                            stages[key].extend(value.reshape(-1).tolist())
                            shapes[key] = [length, *value.shape[1:]]
                    stage_records = {}
                    comparisons = {}
                    for key, values in stages.items():
                        stage_records[key] = dict(shape=shapes[key], dtype='float32', values=values,
                            data_sha256=hashlib.sha256(f32_bytes(values)).hexdigest())
                        native = captured[native_prefix + key][args.visit]
                        native_shape, native_stage = tensor_record(native)
                        if native_shape != shapes[key] or native['dtype'] != 'Float32':
                            raise ValueError(f'Rust validation stage geometry/dtype mismatch: {key}')
                        comparisons[key] = differences(values, native_stage)
                    original_comparison = differences(stages['weighted_output'], expected_output)
                    rust_backend = {'Cpu': 'cpu', 'Gpu': 'metal'}.get(rust['backend'])
                    if rust_backend is None:
                        raise ValueError('unrecognized Rust capture backend')
                    backend_matched = backend == rust_backend
                    result = dict(reference_backend=backend, mode=mode, variant=variant,
                        rust_backend_matches_reference=backend_matched,
                        comparison_scope=('Same-input backend-matched operator validation' if backend_matched else
                            'Cross-backend diagnostic only; not evidence of Rust binding conformance or mismatch'),
                        reference_operand_origin='Original-module captured raw states plus independently decoded frozen checkpoint query; no candidate operands',
                        numerical_qualification='OPEN; independent operator replay and measured differences only; no new or changed thresholds',
                        queries=dict(shape=[queries, width], dtype='float32', values=query,
                            data_sha256=hashlib.sha256(f32_bytes(query)).hexdigest()),
                        stages=stage_records, original_output_comparison=original_comparison,
                        rust_validation_backend=rust['backend'], rust_stage_comparisons=comparisons,
                        rust_raw_input_identity=hashlib.sha256(f32_bytes(native_raw_values)).hexdigest() == hashlib.sha256(f32_bytes(states)).hexdigest())
                    path = args.output / f'{backend}-{mode}-{variant}.json'
                    path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
                    files[path.name] = sha(path)
                    summary.append(dict(backend=backend, mode=mode, variant=variant,
                        original_output_comparison=original_comparison,
                        rust_weighted_output_comparison=comparisons['weighted_output']))
    metadata = dict(mlx_version=version, generator_sha256=sha(Path(__file__)), architecture_sha256=ARCHITECTURE_SHA,
        original_trace_sha256=sha(args.original_trace), checkpoint_sha256=CHECKPOINT_SHA,
        name_mapping_sha256=sha(mapping), rust_trace_sha256=sha(args.rust_trace),
        query_identity={**query_identity, 'rust_capture_matches_exact_f32_bytes': True},
        raw_state_identity=dict(shape=[length, block_count + 1, width], dtype='float32',
            original_data_sha256=hashlib.sha256(f32_bytes(states)).hexdigest(),
            rust_matches_exact_f32_bytes=f32_bytes(native_raw_values) == f32_bytes(states)),
        contract='Pinned original BlockAttentionResidual F32 square/mean/rsqrt, shared checkpoint queries, post-matmul scale, precise softmax, weighted normalized states',
        variant_boundary='maintained-reciprocal-sqrt is an explicitly labeled operator comparison, not a change to the original oracle',
        limitation='Neither this replay nor measured differences replace frozen Torch model references or establish a new state tolerance/production qualification',
        files=files, comparisons=summary)
    (args.output / 'provenance.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata))


if __name__ == '__main__':
    main()
