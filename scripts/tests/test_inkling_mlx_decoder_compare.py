"""Reject incomplete, mismatched or numerically failing decoder evidence."""
import copy
import contextlib
import io
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    'inkling_mlx_decoder_compare', Path(__file__).resolve().parents[1] / 'inkling_mlx_decoder_compare.py')
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


def reference():
    layers = []
    for application, (physical, slot) in compare.mapping().items():
        kv = dict(shape=[1, 2, 1, 8], dtype='bfloat16', values=[0.0] * 16)
        conv = {str(i): dict(shape=[3, 16 if i < 2 else 32], dtype='float32',
                            values=[0.0] * (48 if i < 2 else 96)) for i in range(4)}
        layers.append(dict(application=application, physical_layer=physical, reference_slot=slot,
                           keys=copy.deepcopy(kv), values=copy.deepcopy(kv), conv=conv))
    return dict(backend='Cpu', mode='full', tokens=[1], continuation_tokens=[],
                snapshots=[dict(length=1, layers=layers)], prompt_logits=[[0.0] * 64], continuation_logits=[])


def audit(ref):
    states = []
    for (length, application, slot, name), (shape, dtype, values) in compare.reference_states(ref).items():
        states.append(dict(label=f'Cpu full length={length} application={application} reference_slot={slot} {name}',
                           source_dtype=dtype, reference_comparison=dict(
                               shape=shape, actual_values=values,
                               actual_f32_bits=[compare.f32_bits(x) for x in values])))
    return dict(backend=ref['backend'], mode=ref['mode'], tokens=ref['tokens'],
                continuation_tokens=ref['continuation_tokens'], applications=48,
                actual_state_values_captured=True, actual_state_tensors=states,
                actual_prompt_logits=ref['prompt_logits'], actual_continuation_logits=[],
                strict_state_diagnostic=dict(absolute_error_exclusive=0.02,
                                             pointwise_relative_error_exclusive=0.01))


class DecoderComparisonTests(unittest.TestCase):
    def test_canonical_cli_cannot_omit_original_evidence(self):
        with patch('sys.argv', ['compare', '--references', 'unused', '--audits', 'unused', '--output', 'unused']):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    compare.main()
        self.assertEqual(raised.exception.code, 2)

    def test_unified_outcome_requires_every_reference_and_backend(self):
        complete = [dict(backend=backend, mode=mode, passed=True)
                    for backend in ('Cpu', 'Gpu') for mode in compare.MODES]
        self.assertTrue(all(compare.unified_verdict(complete, complete, complete)))
        for index in range(3):
            reports = [copy.deepcopy(complete) for _ in range(3)]
            reports[index][0]['passed'] = False
            self.assertFalse(all(compare.unified_verdict(*reports)))
            reports[index] = []
            with self.assertRaisesRegex(ValueError, 'requires all original and MLX evidence'):
                compare.unified_verdict(*reports)

    def test_complete_matching_states_and_logits(self):
        ref = reference()
        result = compare.compare(ref, audit(ref))
        self.assertTrue(result['passed'])
        self.assertEqual(result['state_tensors'], 288)

    def test_missing_or_duplicate_application_is_rejected(self):
        for duplicate in [False, True]:
            ref = reference()
            if duplicate:
                ref['snapshots'][0]['layers'][-1] = ref['snapshots'][0]['layers'][0]
            else:
                ref['snapshots'][0]['layers'].pop()
            with self.assertRaises(ValueError):
                compare.reference_states(ref)

    def test_cache_slot_mapping_is_checked(self):
        ref = reference()
        ref['snapshots'][0]['layers'][18]['reference_slot'] = 18
        with self.assertRaisesRegex(ValueError, 'identity mismatch'):
            compare.reference_states(ref)

    def test_relative_and_absolute_gates_both_apply(self):
        self.assertFalse(compare.errors([0.00102], [0.001], 'small')['passed'])
        self.assertFalse(compare.errors([100.03125], [100.0], 'large')['passed'])
        self.assertTrue(compare.errors([1.001], [1.0], 'within')['passed'])

    def test_backend_and_mode_must_match(self):
        ref = reference()
        for field, value in [('backend', 'Gpu'), ('mode', 'incremental')]:
            native = audit(ref)
            native[field] = value
            with self.assertRaisesRegex(ValueError, 'backend or execution mode mismatch'):
                compare.compare(ref, native)

    def test_changed_threshold_is_rejected(self):
        ref = reference()
        native = audit(ref)
        native['strict_state_diagnostic']['pointwise_relative_error_exclusive'] = 0.02
        with self.assertRaisesRegex(ValueError, 'thresholds changed'):
            compare.compare(ref, native)

    def test_nonfinite_or_false_bf16_payload_is_rejected(self):
        for value in [float('nan'), 0.1]:
            with self.assertRaises(ValueError):
                compare.tensor(dict(shape=[1], dtype='bfloat16', values=[value]))

    def test_original_convolution_cache_uses_only_future_required_tail(self):
        shape, kind, values = compare.canonical_convolution(
            dict(shape=[1, 2, 4], dtype='float32', values=[100, 1, 2, 3, 200, 4, 5, 6]))
        self.assertEqual((shape, kind, values), ([3, 2], 'float32', [1, 4, 2, 5, 3, 6]))

    def test_unchecked_extra_native_state_cannot_pass(self):
        ref = reference()
        native = audit(ref)
        extra = copy.deepcopy(native['actual_state_tensors'][0])
        extra['label'] = extra['label'].replace('length=1', 'length=2')
        native['actual_state_tensors'].append(extra)
        with self.assertRaisesRegex(ValueError, 'snapshot boundary'):
            compare.compare(ref, native)

    def test_both_sides_missing_states_cannot_pass_logits_only(self):
        ref = reference()
        native = audit(ref)
        ref['snapshots'] = []
        native['actual_state_tensors'] = []
        with self.assertRaisesRegex(ValueError, 'snapshot boundary'):
            compare.compare(ref, native)

    def test_reference_serialization_aliases(self):
        self.assertEqual(compare.tensor(dict(shape=[1], dtype='BF16', values=[1.0])),
                         ([1], 'bfloat16', [1.0]))
        self.assertEqual(compare.tensor(dict(shape=[1], dtype='F32', values=[0.1]))[1], 'float32')


if __name__ == '__main__':
    unittest.main()
