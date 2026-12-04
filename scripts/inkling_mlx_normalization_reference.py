#!/usr/bin/env python3
"""Pinned-MLX weighted RMS replay from original captures and checkpoint scales.

This diagnostic does not change the frozen model/state acceptance policy. Rust
records are validation data only; operands and weights come independently from
original-module captures and the frozen original checkpoint.
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
import struct
from pathlib import Path

from inkling_mlx_retrieval_reference import (
    ARCHITECTURE_SHA, CHECKPOINT_SHA, MAPPING_SHA, differences, f32_bytes, sha, tensor_record,
)


def decode_weight(checkpoint, mapping, physical):
    if sha(checkpoint) != CHECKPOINT_SHA or sha(mapping) != MAPPING_SHA:
        raise ValueError('checkpoint/name mapping identity differs from frozen contract')
    target = f'model.language_model.layers.{physical}.input_layernorm.weight'
    entries = [entry for entry in json.loads(mapping.read_text())['mappings'] if entry['target'] == target]
    if len(entries) != 1:
        raise ValueError('normalizer weight mapping must be unique')
    data = checkpoint.read_bytes()
    count = struct.unpack('<Q', data[:8])[0]
    entry = json.loads(data[8:8 + count])[entries[0]['source']]
    if entry['shape'] != [32] or entry['dtype'] not in ('F32', 'BF16'):
        raise ValueError('unexpected frozen normalizer metadata')
    start, end = entry['data_offsets']
    payload = data[8 + count + start:8 + count + end]
    if entry['dtype'] == 'F32':
        values = list(struct.unpack('<32f', payload))
    else:
        values = [struct.unpack('<f', struct.pack('<I', bits << 16))[0]
            for bits in struct.unpack('<32H', payload)]
    return values, dict(source=entries[0]['source'], target=target, shape=entry['shape'],
        storage_dtype=entry['dtype'], storage_sha256=hashlib.sha256(payload).hexdigest(),
        compute_dtype='float32', compute_data_sha256=hashlib.sha256(f32_bytes(values)).hexdigest())


def original_case(path, physical, index, branch):
    provenance = json.loads((path.parent / 'provenance.json').read_text())
    if provenance['architecture_sha256'] != ARCHITECTURE_SHA or provenance['checkpoint_sha256'] != CHECKPOINT_SHA:
        raise ValueError('original trace identity differs from frozen contract')
    if provenance['sequence_components_sha256'] != sha(path):
        raise ValueError('original trace digest changed')
    capture = json.loads(path.read_text())
    if capture['physical_layer'] != physical:
        raise ValueError('wrong original selected physical layer')
    prompt = next(chunk for chunk in capture['chunks'] if chunk['phase'] == 'prompt' and chunk['start'] == 0)
    components = prompt['components']
    normalization = components[f'model.layers.{physical}.input_layernorm'][index]
    shape, operands = tensor_record(normalization['inputs'][0])
    output_shape, expected = tensor_record(normalization['output'])
    bf16_record = components[f'model.layers.{physical}.self_attn.{branch}_proj.linear'][2]['inputs'][0]
    bf16_shape, bf16 = tensor_record(bf16_record)
    if shape != [1, 8, 32] or output_shape != shape or bf16_shape != shape:
        raise ValueError('expected original full8 hidden32 normalization geometry')
    if normalization['inputs'][0]['dtype'] != 'torch.float32' or normalization['output']['dtype'] != 'torch.float32':
        raise ValueError('weighted normalization must consume/return original F32 message values')
    config = json.loads((path.parent / 'config.json').read_text())
    eps = config['text_config']['rms_norm_eps']
    if eps != 1e-6:
        raise ValueError('frozen normalization epsilon changed')
    return operands, expected, bf16, eps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original-layer6-trace', type=Path, required=True)
    parser.add_argument('--original-layer16-trace', type=Path, required=True)
    parser.add_argument('--original-source', type=Path, required=True)
    parser.add_argument('--rust-norm-diagnostic', type=Path, required=True)
    parser.add_argument('--name-mapping', type=Path)
    parser.add_argument('--backend', choices=('cpu', 'metal', 'both'), default='both')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.output.exists() or args.output.resolve().is_relative_to(root):
        raise ValueError('reference output must be a new external directory')
    if sha(args.original_source) != ARCHITECTURE_SHA:
        raise ValueError('original RMS architecture changed')
    source = args.original_source.read_text()
    for text in ('variance = hidden_states.pow(2).mean(-1, keepdim=True)',
                 'hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)',
                 'return (self.weight * hidden_states).to(input_dtype)'):
        if text not in source:
            raise ValueError('review pinned original weighted RMS equation')
    native = json.loads(args.rust_norm_diagnostic.read_text())['records']
    mapping = args.name_mapping or root / 'crates/families/inkling/tests/fixtures/original-names.json'
    cases = []
    for application, physical, index, branch, token, channel, path in (
        (30, 6, 5, 'k', 3, 31, args.original_layer6_trace),
        (40, 16, 6, 'v', 6, 4, args.original_layer16_trace),
    ):
        operands, expected, expected_bf16, eps = original_case(path, physical, index, branch)
        weight, identity = decode_weight(path.parent / 'model-00001-of-00001.safetensors', mapping, physical)
        selected = [entry for entry in native if entry['application'] == application]
        if len(selected) != 4:
            raise ValueError('expected both backends and both operand variants in Rust diagnostic')
        for entry in selected:
            if f32_bytes(entry['weight_values']) != f32_bytes(weight):
                raise ValueError('Rust normalizer weight differs from independently decoded checkpoint')
            if entry['operand'] == 'original_captured' and f32_bytes(entry['operand_values']) != f32_bytes(operands):
                raise ValueError('Rust same-operand diagnostic differs from independent original operand')
        cases.append(dict(application=application, physical=physical, branch=branch,
            token=token, channel=channel, original_trace=path, operands=operands,
            expected=expected, expected_bf16=expected_bf16, epsilon=eps,
            weight=weight, weight_identity=identity))
    import mlx.core as mx
    version = importlib.metadata.version('mlx')
    if version != '0.32.5' or mx.__version__ != version:
        raise ValueError('requires pinned distribution/native MLX0.32.5')
    args.output.mkdir(parents=True)
    files, summary = {}, []
    for backend, device, native_backend in [('cpu', mx.cpu, 'Cpu'), ('metal', mx.gpu, 'Gpu')]:
        if args.backend not in ('both', backend):
            continue
        if backend == 'metal' and not mx.metal.is_available():
            raise RuntimeError('requested Metal reference backend unavailable')
        with mx.stream(mx.new_stream(device)):
            for case in cases:
                same_native = [entry for entry in native if entry['application'] == case['application']
                    and entry['backend'] == native_backend and entry['operand'] == 'original_captured']
                if len(same_native) != 1:
                    raise ValueError('backend-matched Rust original-operand record must be unique')
                same_native = same_native[0]
                for chunk in (8, 1, 2, 3, 5):
                    mode = 'full8' if chunk == 8 else 'incremental1' if chunk == 1 else f'chunk{chunk}'
                    for variant in ('shared-native-rms', 'maintained-reciprocal-sqrt', 'original-rsqrt'):
                        stages, shape_records = {}, {}
                        for start in range(0, 8, chunk):
                            stop = min(start + chunk, 8)
                            x = mx.array(case['operands'][start * 32:stop * 32], dtype=mx.float32).reshape(stop - start, 32)
                            weight = mx.array(case['weight'], dtype=mx.float32)
                            current = dict(input=x)
                            if variant == 'shared-native-rms':
                                result = mx.fast.rms_norm(x, weight, case['epsilon'])
                            else:
                                variance = mx.mean(mx.square(x), axis=-1, keepdims=True)
                                inverse = (1.0 / mx.sqrt(variance + case['epsilon']) if variant == 'maintained-reciprocal-sqrt'
                                    else mx.rsqrt(variance + case['epsilon']))
                                normalized = x * inverse
                                result = weight * normalized
                                current.update(mean_square=variance, inverse_rms=inverse, normalized=normalized)
                            current.update(weighted_output=result, bf16_output=result.astype(mx.bfloat16).astype(mx.float32))
                            mx.eval(*current.values())
                            for key, value in current.items():
                                stages.setdefault(key, []).extend(value.reshape(-1).tolist())
                                shape_records[key] = [8, *value.shape[1:]]
                        target = case['token'] * 32 + case['channel']
                        comparisons = dict(original_raw=differences(stages['weighted_output'], case['expected']),
                            original_bf16=differences(stages['bf16_output'], case['expected_bf16']))
                        if variant != 'original-rsqrt':
                            name = 'shared_native_rms_values' if variant == 'shared-native-rms' else 'existing_values'
                            comparisons['backend_matched_rust_same_operand'] = differences(stages['weighted_output'], same_native[name])
                        result = dict(status='Independent same-operand operator diagnostic; state qualification OPEN',
                            backend=backend, rust_backend=native_backend, backend_matched=True,
                            rust_comparison_geometry='full8 diagnostic',
                            geometry_matches_rust_capture=chunk == 8,
                            comparison_scope=('Same-backend/same-operand/same-geometry operator comparison' if chunk == 8 else
                                'Same-backend/same-operand cross-geometry diagnostic against Rust FULL8; not a same-geometry binding check'),
                            application=case['application'], physical_layer=case['physical'], branch=case['branch'],
                            mode=mode, variant=variant, epsilon=case['epsilon'],
                            operand_origin='Original module input only; weights independently decoded from pinned checkpoint',
                            target=dict(token=case['token'], channel=case['channel'],
                                original_raw=case['expected'][target], replay_raw=stages['weighted_output'][target],
                                original_bf16=case['expected_bf16'][target], replay_bf16=stages['bf16_output'][target]),
                            weight=dict(identity=case['weight_identity'], values=case['weight'], rust_exact_bytes=True),
                            stages={key:dict(shape=shape_records[key], dtype='float32', values=values,
                                data_sha256=hashlib.sha256(f32_bytes(values)).hexdigest())for key, values in stages.items()},
                            comparisons=comparisons)
                        file = args.output / f'{backend}-app{case["application"]}-{mode}-{variant}.json'
                        file.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
                        files[file.name] = sha(file)
                        summary.append({key:result[key]for key in ('backend','application','mode','variant','target','comparisons')})
    metadata = dict(status='Independent pinned-MLX source-equation replay; no numerical tolerance or qualification change',
        mlx_version=version, generator_sha256=sha(Path(__file__)), architecture_sha256=ARCHITECTURE_SHA,
        checkpoint_sha256=CHECKPOINT_SHA, name_mapping_sha256=sha(mapping),
        original_trace_sha256={str(path):sha(path)for path in (args.original_layer6_trace,args.original_layer16_trace)},
        rust_diagnostic_sha256=sha(args.rust_norm_diagnostic),
        weight_identity='All Rust diagnostic weight values exactly match independently decoded checkpoint F32 compute values',
        limitations='Shared-native-rms delegates to public MLX RMSNorm; operator comparison is not a new state threshold, source-oracle replacement, GPU model measurement or production qualification',
        files=files, comparisons=summary)
    (args.output / 'provenance.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata))


if __name__ == '__main__':
    main()
