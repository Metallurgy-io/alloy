"""Execute the fast hook with bounded fake tools; never start native builds."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

HOOK = Path(__file__).parents[1] / "hooks/pre-push"


class PrePushContractTests(unittest.TestCase):
    def execute(self, fail="", restricted=False):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "ts/cli").mkdir(parents=True)
            home = root / "home"
            tools = home / ".local/bin"
            tools.mkdir(parents=True)
            for name in ("git", "cargo", "python3", "ruby", "node", "npm"):
                script = tools / name
                script.write_text('#!/bin/sh\nname="${0##*/}"\n'
                                  'printf "%s %s\\n" "$name" "$*" >> "$HOOK_LOG"\n'
                                  'if [ "$name" = "$FAIL_TOOL" ]; then exit 9; fi\n'
                                  'if [ "$name" = git ]; then printf "%s\\n" "$HOOK_ROOT"; fi\n')
                script.chmod(0o755)
            launcher = root / "launcher"
            launcher.mkdir()
            uname = launcher / "uname"
            uname.write_text("#!/bin/sh\nprintf 'Darwin\\n'\n")
            uname.chmod(0o755)
            log = root / "calls"
            env = dict(os.environ, HOME=str(home), PATH=str(launcher) + os.pathsep + ("" if restricted else str(tools) + os.pathsep) + os.defpath,
                       HOOK_LOG=str(log), HOOK_ROOT=str(root), FAIL_TOOL=fail)
            env.pop("SKIP_HOOKS", None)
            result = subprocess.run(["/bin/bash", str(HOOK)], input="", text=True,
                                    env=env, capture_output=True, timeout=10)
            return result, log.read_text()

    def test_fast_hook_runs_source_checks_without_native_requalification(self):
        result, calls = self.execute()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("cargo fmt --all -- --check", calls)
        self.assertIn("python3 -B -m unittest discover", calls)
        self.assertIn("ruby scripts/tests/ci_partition_test.rb", calls)
        self.assertIn("npm ci", calls)
        self.assertIn("npm test", calls)
        self.assertIn("--test-concurrency=1", calls)
        self.assertNotIn("cargo test", calls)
        self.assertNotIn("docker", calls)

    def test_failed_source_check_stops_push(self):
        for tool in ("cargo", "python3", "ruby", "node", "npm"):
            with self.subTest(tool=tool):
                result, _ = self.execute(tool)
                self.assertEqual(result.returncode, 9)

    def test_gui_system_path_finds_installed_source_tools(self):
        result, calls = self.execute(restricted=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("cargo fmt", calls)
        self.assertIn("npm test", calls)
