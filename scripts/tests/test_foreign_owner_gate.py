import importlib.util
from pathlib import Path
import unittest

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


if __name__ == "__main__":
    unittest.main()
