"""Reject silent source/policy drift without importing native MLX."""
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location('precision_contract', Path(__file__).parents[1] / 'inkling_precision_contract.py')
contract = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(contract)


class PrecisionContractTests(unittest.TestCase):
    def test_unknown_policy_rejected(self):
        changed = dict(contract.POLICY, universal_equivalence='true')
        with self.assertRaisesRegex(ValueError, 'policy'):
            contract.validate_policy(changed)

    def test_changed_original_acceptance_rejected(self):
        changed = dict(contract.POLICY, acceptance='original failed gate now passes')
        with self.assertRaisesRegex(ValueError, 'policy'):
            contract.validate_policy(changed)

    def test_source_mutation_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'source.py'
            source.write_text('original')
            pins = {'one': {'sha256': hashlib.sha256(b'original').hexdigest(), 'identities': []}}
            with patch.object(contract, 'SOURCE_PINS', pins):
                result = contract.generate_contract({'one': str(source)})
                self.assertEqual(result['original_gate_status'], 'required evidence; historical failures remain failures')
                self.assertEqual(result['required_evidence'], ['original_torch', 'independent_mlx'])
                self.assertEqual(result['required_backends'], ['Cpu', 'Gpu'])
                self.assertNotIn('selection', result['state_qualification'])
                source.write_text('changed')
                with self.assertRaisesRegex(ValueError, 'source changed'):
                    contract.generate_contract({'one': str(source)})

    def test_missing_or_unknown_identity_rejected(self):
        for paths in ({}, {'unknown': 'unused'}):
            with self.assertRaisesRegex(ValueError, 'identity'):
                contract.generate_contract(paths)

    def test_policy_distinguishes_equation_from_framework_and_chronology(self):
        self.assertIn('not Torch bitwise equivalence', contract.POLICY['mlx_norm'])
        self.assertIn('after existing Rust implementation', contract.POLICY['chronology'])
        self.assertIn('only tested operands', contract.POLICY['exact_quantization'])


if __name__ == '__main__':
    unittest.main()
