import importlib.util
from pathlib import Path
import unittest
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci.plugin_gate_results import validate_test_log

spec = importlib.util.spec_from_file_location("foreign_owner_gate", Path(__file__).resolve().parents[1] / "ci" / "foreign_owner_gate.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


class ForeignOwnerGateTests(unittest.TestCase):
    def test_personal_mac_never_receives_elevation(self):
        for uid in [0, 501]:
            for model in ["Mac16,6", "", "VirtualMac2,1 unexpected"]:
                with self.subTest(uid=uid, model=model), self.assertRaises(RuntimeError):
                    gate.privilege_prefix("darwin", uid, model=model)

    def test_only_root_linux_container_can_run_directly(self):
        self.assertEqual(gate.privilege_prefix("linux", 0, container=True), ["/usr/bin/env", "TMPDIR=/tmp"])
        for uid, container in [(0, False), (1001, True), (1001, False)]:
            with self.subTest(uid=uid, container=container), self.assertRaises(RuntimeError):
                gate.privilege_prefix("linux", uid, container=container)

    def test_virtual_mac_elevates_only_exact_test_with_system_temporary_directory(self):
        self.assertEqual(gate.privilege_prefix("darwin", 501, model="VirtualMac2,1"),
                         ["/usr/bin/sudo", "-n", "/usr/bin/env", "TMPDIR=/private/tmp"])
        self.assertEqual(gate.privilege_prefix("darwin", 0, model="VirtualMac2,1"),
                         ["/usr/bin/env", "TMPDIR=/private/tmp"])



class PrivilegedEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.ordinary = f"test {gate.CASE} ... ignored, requires root\ntest ordinary ... ok\ntest result: ok. 1 passed; 0 failed; 1 ignored;"
        self.privileged = f"test {gate.CASE} ... ok\ntest result: ok. 1 passed; 0 failed; 0 ignored;"

    def test_ignored_case_requires_its_own_exact_passing_execution(self):
        self.assertEqual(validate_test_log("all-targets.log", self.ordinary, self.privileged), [gate.CASE])
        for proof in ["", self.privileged.replace(gate.CASE, "another_test"), self.privileged.replace("1 passed", "0 passed"), self.privileged.replace("0 ignored", "1 ignored")]:
            with self.subTest(proof=proof), self.assertRaises(ValueError):
                validate_test_log("all-targets.log", self.ordinary, proof)

    def test_other_ignored_tests_and_failed_or_empty_runs_never_pass(self):
        for name, text in [("named.log", self.ordinary), ("all-targets.log", self.ordinary.replace(gate.CASE, "another_test")),
                           ("all-targets.log", self.ordinary.replace("1 ignored", "2 ignored")),
                           ("named.log", "test result: ok. 0 passed; 0 failed; 0 ignored;"),
                           ("named.log", "test result: ok. 1 passed; 1 failed; 0 ignored;")]:
            with self.subTest(name=name, text=text), self.assertRaises(ValueError):
                validate_test_log(name, text, self.privileged)

    def test_an_ordinary_passing_gate_needs_no_exception(self):
        self.assertEqual(validate_test_log("named.log", "test result: ok. 3 passed; 0 failed; 0 ignored;"), [])


if __name__ == "__main__":
    unittest.main()
