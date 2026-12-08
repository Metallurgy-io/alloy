#!/usr/bin/env python3
"""Compare independently generated MLX decoder states with native captures.

The original Torch gate remains separate. This check enforces its unchanged
absolute AND pointwise-relative limits on every matching MLX state and logit.
It never feeds native tensors into reference generation.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct

CHECKPOINT_SHA = '557ed18418c4fc839bb855f4d54ed7b660dac37a2e1229ae45e4959a9ff5f2d9'
ARCHITECTURE_SHA = '6c2ea1859c77b8f255facaaa1ede45dc9d77ab4573a0fcc89c96f8b033eaddb5'
CONFIG_SHA = '65694768c523a8f3142b800bec4237ef8af832a5102aa9f0bce32f4e004c0eda'
ABSOLUTE = struct.unpack('<f', struct.pack('<f', 0.02))[0]
RELATIVE = struct.unpack('<f', struct.pack('<f', 0.01))[0]
MODES = ('incremental', 'full', 'chunk2', 'chunk3', 'chunk5')
LABEL = re.compile(r'^\S+ \S+ length=(\d+) application=(\d+) reference_slot=(\d+) (keys|values|convolution=[0-3])$')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def f32_bits(value):
    return struct.unpack('<I', struct.pack('<f', value))[0]


def dtype(value):
    names = {'torch.float32': 'float32', 'Float32': 'float32', 'mlx.core.float32': 'float32', 'F32': 'float32',
             'torch.bfloat16': 'bfloat16', 'BFloat16': 'bfloat16', 'mlx.core.bfloat16': 'bfloat16', 'BF16': 'bfloat16'}
    return names.get(value, value)


def tensor(record):
    shape, values = record['shape'], record['values']
    require(all(type(x) is int and x >= 0 for x in shape), 'invalid tensor shape')
    require(math.prod(shape) == len(values), 'tensor shape/value count mismatch')
    require(all(isinstance(x, (float, int)) and math.isfinite(x) for x in values), 'nonfinite tensor')
    kind = dtype(record['dtype'])
    require(kind in ('float32', 'bfloat16'), 'unexpected tensor dtype')
    bits = [f32_bits(x) for x in values]
    if kind == 'bfloat16':
        require(all(x & 0xffff == 0 for x in bits), 'BF16 tensor has non-BF16 values')
    if 'f32_bits' in record:
        require(bits == record['f32_bits'], 'tensor values/bit patterns disagree')
    return list(shape), kind, list(values)


def canonical_convolution(record):
    shape, kind, values = tensor(record)
    require(kind == 'float32', 'convolution cache must be F32')
    if len(shape) == 3:
        require(shape[0] == 1 and shape[2] >= 1, 'invalid original convolution geometry')
        channels, kernel = shape[1:]
        values = [values[channel * kernel + time]
                  for time in range(1, kernel) for channel in range(channels)]
        shape = [kernel - 1, channels]
    require(len(shape) == 2, 'convolution cache must have explicit history/channel axes')
    return shape, kind, values


def mapping():
    execution = list(range(6)) + list(range(6, 18)) * 3 + list(range(18, 24))
    visits, output = {}, {}
    for application, physical in enumerate(execution):
        visit = visits.get(physical, 0)
        visits[physical] = visit + 1
        slot = physical if visit == 0 else 24 + (visit - 1) * 12 + physical - 6
        output[application] = (physical, slot)
    require({x[1] for x in output.values()} == set(range(48)), 'non-bijective reference mapping')
    return output


def expected_lengths(reference):
    mode = reference['mode']
    require(mode in MODES and len(reference['tokens']) > 0, 'invalid execution mode or empty prompt')
    count = len(reference['tokens'])
    size = 1 if mode == 'incremental' else count if mode == 'full' else int(mode[5:])
    return [min(start + size, count) for start in range(0, count, size)] + list(
        range(count + 1, count + len(reference['continuation_tokens']) + 1))


def reference_states(reference):
    output, identities = {}, mapping()
    lengths = []
    for snapshot in reference['snapshots']:
        length = snapshot['length']
        require(type(length) is int and length > 0 and length not in lengths, 'duplicate/invalid snapshot boundary')
        lengths.append(length)
        require(len(snapshot['layers']) == 48, 'reference must contain all 48 applications')
        seen = set()
        for layer in snapshot['layers']:
            application = layer['application']
            require(type(application) is int and application in identities and application not in seen,
                    'duplicate/invalid application')
            seen.add(application)
            physical, slot = identities[application]
            require(layer['physical_layer'] == physical and layer['reference_slot'] == slot,
                    'reference application/physical/cache identity mismatch')
            for name in ('keys', 'values'):
                shape, kind, values = tensor(layer[name])
                require(len(shape) == 4 and shape[0] == 1 and shape[1] == 2 and shape[3] == 8,
                        'invalid independent KV geometry')
                retained = min(length, 3) if physical in {x for x in range(24) if x % 6 != 5} else length
                require(shape[2] == retained and kind == 'bfloat16', 'KV retained history/dtype mismatch')
                output[length, application, slot, name] = (shape, kind, values)
            require(set(layer['conv']) == {'0', '1', '2', '3'}, 'incomplete convolution state')
            for conv in range(4):
                state = canonical_convolution(layer['conv'][str(conv)])
                require(state[0] == [3, 16 if conv < 2 else 32], 'convolution history/channel geometry differs from pinned config')
                output[length, application, slot, f'convolution={conv}'] = state
    require(lengths == expected_lengths(reference), 'reference must contain every matching-mode snapshot boundary')
    return output


def native_states(audit):
    require(audit['applications'] == 48 and audit['actual_state_values_captured'] is True,
            'native audit must retain all 48 actual states')
    gate = audit['strict_state_diagnostic']
    require(f32_bits(gate['absolute_error_exclusive']) == f32_bits(ABSOLUTE)
            and f32_bits(gate['pointwise_relative_error_exclusive']) == f32_bits(RELATIVE),
            'native strict state thresholds changed')
    output = {}
    for record in audit['actual_state_tensors']:
        if ' cancelled rollback ' in record['label']:
            continue
        require(record['label'].startswith(audit['backend'] + ' ' + audit['mode'] + ' '),
                'native cache label backend/mode differs')
        match = LABEL.fullmatch(record['label'])
        require(match is not None, 'unrecognized native cache identity')
        length, application, slot = map(int, match.groups()[:3])
        key = length, application, slot, match[4]
        require(application in mapping() and mapping()[application][1] == slot,
                'native application/cache slot identity differs')
        require(key not in output, 'duplicate native cache identity')
        compared = record['reference_comparison']
        values = compared['actual_values']
        require([f32_bits(x) for x in values] == compared['actual_f32_bits'], 'native state bits changed')
        shape, kind, values = tensor(dict(shape=compared['shape'], dtype=record['source_dtype'], values=values))
        output[key] = shape, kind, values
    expected = {(length, application, slot, name) for length in expected_lengths(audit)
                for application, (_, slot) in mapping().items()
                for name in ('keys', 'values', 'convolution=0', 'convolution=1', 'convolution=2', 'convolution=3')}
    require(set(output) == expected, 'native capture must contain every application and snapshot boundary')
    return output


def original_reference(directory, mode, backend):
    """Read preserved Torch states; never rewrite them as MLX references."""
    calibration = json.loads((directory / 'sequence-mode-reference-calibration.json').read_text())
    gates = calibration['gates']
    require(f32_bits(gates['absolute_error_exclusive']) == f32_bits(ABSOLUTE)
            and f32_bits(gates['pointwise_relative_error_exclusive']) == f32_bits(RELATIVE),
            'original reference thresholds changed')
    base = directory / f'tiny-original-{mode}-state-reference-v1'
    logits_path = base / 'original_quantized_reference.json'
    states_path = base / 'original_quantized_cache.json'
    identity = calibration['identities'][mode]
    require(digest(logits_path) == identity['reference_sha256']
            and digest(states_path) == identity['cache_sha256'], 'preserved original reference digest changed')
    require(digest(base / 'model-00001-of-00001.safetensors') == CHECKPOINT_SHA,
            'original checkpoint identity changed')
    require(digest(base / 'config.json') == CONFIG_SHA, 'original model configuration changed')
    logits = json.loads(logits_path.read_text())
    snapshots = []
    for snapshot in json.loads(states_path.read_text()):
        require(len(snapshot['layers']) == 48, 'original reference must contain all 48 states')
        layers = []
        for application, (physical, slot) in mapping().items():
            state = snapshot['layers'][slot]
            layers.append(dict(application=application, physical_layer=physical, reference_slot=slot,
                               keys=state['keys'], values=state['values'], conv=state['conv']))
        snapshots.append(dict(length=snapshot['length'], layers=layers))
    return dict(backend=backend, mode=mode, tokens=logits['tokens'],
                continuation_tokens=logits['continuation_tokens'], snapshots=snapshots,
                prompt_logits=logits['incremental_logits' if mode == 'incremental' else 'sequence_logits'],
                continuation_logits=logits['continuation_logits'])


def compare_reference_pair(expected, actual):
    """Calibrate source/MLX variation separately from native Rust comparisons."""
    require(expected['backend'] == actual['backend'] and expected['mode'] == actual['mode'],
            'reference pair backend/mode mismatch')
    require(expected['tokens'] == actual['tokens'] and expected['continuation_tokens'] == actual['continuation_tokens'],
            'reference pair tokens differ')
    left, right = reference_states(expected), reference_states(actual)
    require(set(left) == set(right), 'reference pair cache coverage mismatch')
    results = []
    for key in sorted(left):
        shape, kind, values = left[key]
        actual_shape, actual_kind, actual_values = right[key]
        require(shape == actual_shape and kind == actual_kind, f'{key}: reference pair shape/dtype differs')
        results.append(errors(actual_values, values, str(key)))
    for name in ('prompt_logits', 'continuation_logits'):
        require(len(expected[name]) == len(actual[name]), 'reference pair logits count differs')
        for index, (a, b) in enumerate(zip(actual[name], expected[name])):
            require(len(a) == len(b) == 64, 'reference pair logits shape differs')
            results.append(errors(a, b, f'{name}[{index}]'))
    return dict(backend=actual['backend'], mode=actual['mode'], applications=48,
                state_tensors=len(left), state_values=sum(x['values'] for x in results[:len(left)]),
                state_differing_values=sum(x['differing_values'] for x in results[:len(left)]),
                passed=all(x['passed'] for x in results), tensors=results)


def errors(actual, expected, label):
    require(len(actual) == len(expected), f'{label}: value count mismatch')
    maximum_absolute = maximum_relative = 0.0
    differing = 0
    failures = []
    for index, (a, b) in enumerate(zip(actual, expected)):
        require(math.isfinite(a) and math.isfinite(b), f'{label}: nonfinite value')
        absolute = abs(a - b)
        relative = absolute / max(abs(b), 1e-20)
        maximum_absolute = max(maximum_absolute, absolute)
        maximum_relative = max(maximum_relative, relative)
        differing += f32_bits(a) != f32_bits(b)
        if not (absolute < ABSOLUTE and relative < RELATIVE):
            failures.append(dict(index=index, actual=a, expected=b, absolute=absolute, relative=relative))
    return dict(label=label, values=len(actual), differing_values=differing,
                maximum_absolute=maximum_absolute, maximum_pointwise_relative=maximum_relative,
                passed=not failures, failures=failures)


def compare(reference, audit):
    require(reference['backend'] == audit['backend'] and reference['mode'] == audit['mode'],
            'reference/native backend or execution mode mismatch')
    require(reference['tokens'] == audit['tokens'] and reference['continuation_tokens'] == audit['continuation_tokens'],
            'reference/native token sequence mismatch')
    expected, actual = reference_states(reference), native_states(audit)
    require(set(expected) == set(actual), 'reference/native cache coverage mismatch')
    results = []
    for key in sorted(expected):
        shape, kind, values = expected[key]
        native_shape, native_kind, native_values = actual[key]
        require(shape == native_shape and kind == native_kind, f'{key}: shape/dtype mismatch')
        results.append(errors(native_values, values, str(key)))
    for field, native_field in [('prompt_logits', 'actual_prompt_logits'),
                                ('continuation_logits', 'actual_continuation_logits')]:
        rows, native_rows = reference[field], audit[native_field]
        expected_count = len(reference['tokens'] if field == 'prompt_logits' else reference['continuation_tokens'])
        require(len(rows) == len(native_rows) == expected_count, 'missing logits rows')
        for index, (row, native_row) in enumerate(zip(rows, native_rows)):
            require(len(row) == len(native_row) == 64, 'logits vocabulary geometry mismatch')
            results.append(errors(native_row, row, f'{field}[{index}]'))
    return dict(backend=reference['backend'], mode=reference['mode'], applications=48,
                snapshots=len(reference['snapshots']), state_tensors=len(expected),
                state_values=sum(x['values'] for x in results[:len(expected)]),
                state_differing_values=sum(x['differing_values'] for x in results[:len(expected)]),
                passed=all(x['passed'] for x in results), tensors=results)


def unified_verdict(mlx_results, original_results, original_native_results):
    """All mandatory evidence must cover the same backends and modes."""
    expected = {(backend, mode) for backend in ('Cpu', 'Gpu') for mode in MODES}
    verdicts = []
    for results in (mlx_results, original_results, original_native_results):
        identities = [(item['backend'], item['mode']) for item in results]
        require(len(identities) == len(expected) and set(identities) == expected,
                'unified qualification requires all original and MLX evidence on both backends')
        verdicts.append(all(item['passed'] for item in results))
    return tuple(verdicts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--references', type=Path, required=True, help='Independent decoder_manifest.json')
    parser.add_argument('--audits', type=Path, required=True, help='One fresh native capture per backend/mode')
    parser.add_argument('--original-references', type=Path, required=True,
                        help='Required preserved original references; the unified outcome includes their unchanged checks')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), 'comparison output must be new')
    root = Path(__file__).resolve().parents[1]
    require(not args.output.resolve().is_relative_to(root), 'comparison evidence must be outside checkout')
    manifest = json.loads(args.references.read_text())
    require(manifest['reference_kind'] == 'independent_original_mlx' and manifest['mlx_version'] == '0.32.5',
            'independent pinned MLX reference required')
    require(manifest['checkpoint_sha256'] == CHECKPOINT_SHA
            and manifest['architecture_sha256'] == ARCHITECTURE_SHA
            and manifest['config_sha256'] == CONFIG_SHA, 'reference identity differs')
    audits = {}
    for path in sorted(args.audits.glob('*.json')):
        audit = json.loads(path.read_text())
        if 'actual_state_tensors' not in audit:
            continue
        identity = audit['backend'], audit['mode']
        require(identity not in audits, 'ambiguous native capture; use a fresh audit directory')
        audits[identity] = path, audit
    expected = {(backend, mode) for backend in ('Cpu', 'Gpu') for mode in MODES}
    require(set(audits) == expected, 'native captures must cover both backends and all five modes')
    seen, results, identities, original_results, original_native_results = set(), [], [], [], []
    for record in manifest['files']:
        identity = record['backend'], record['mode']
        require(identity in expected and identity not in seen, 'duplicate/unexpected reference identity')
        seen.add(identity)
        path = args.references.parent / record['path']
        require(path.resolve().is_relative_to(args.references.parent.resolve()), 'reference path escapes manifest')
        require(digest(path) == record['sha256'], 'independent reference digest changed')
        reference = json.loads(path.read_text())
        require((reference['backend'], reference['mode']) == identity, 'reference identity differs from manifest')
        audit_path, audit = audits[identity]
        results.append(compare(reference, audit))
        original = original_reference(args.original_references, reference['mode'], reference['backend'])
        original_results.append(compare_reference_pair(original, reference))
        original_native_results.append(compare(original, audit))
        identities.append(dict(reference=str(path), reference_sha256=digest(path),
                               audit=str(audit_path), audit_sha256=digest(audit_path)))
    require(seen == expected, 'independent references must cover all ten backend/mode combinations')
    mlx_passed, original_passed, original_native_passed = unified_verdict(results, original_results, original_native_results)
    passed = mlx_passed and original_passed and original_native_passed
    output = dict(status='PASSED' if passed else 'FAILED',
                  scope='One unified original-source contract; all original and MLX evidence required on CPU and Metal',
                  absolute_error_exclusive=ABSOLUTE, pointwise_relative_error_exclusive=RELATIVE,
                  manifest_sha256=digest(args.references), generator_sha256=digest(Path(__file__)),
                  identities=identities, comparisons=results,
                  mlx_status='PASSED' if mlx_passed else 'FAILED',
                  original_reference_status='PASSED' if original_passed else 'FAILED',
                  original_native_status='PASSED' if original_native_passed else 'FAILED',
                  independent_mlx_vs_original=original_results,
                  native_vs_original=original_native_results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(status=output['status'], mlx_status=output['mlx_status'],
                          original_reference_status=output['original_reference_status'],
                          original_native_status=output['original_native_status'], combinations=len(results),
                          mlx_state_values=sum(x['state_values'] for x in results),
                          mlx_state_differing_values=sum(x['state_differing_values'] for x in results),
                          mlx_failed_tensors=sum(not t['passed'] for x in results for t in x['tensors']),
                          original_native_failed_tensors=sum(not t['passed'] for x in original_native_results for t in x['tensors']),
                          output=str(args.output))))
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
