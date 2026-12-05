#!/usr/bin/env python3
"""Run the distinct-UID storage regression only inside an isolated CI guest."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

CASE = "store::session_store::durable::receipts::tests::foreign_owned_0755_ancestor_is_rejected_without_creating_files"


def privilege_prefix(platform, uid, container=False, model=""):
    if platform == "linux" and container and uid == 0:
        return ["/usr/bin/env", "TMPDIR=/tmp"]
    if platform == "darwin" and re.fullmatch(r"VirtualMac\d+,\d+", model):
        prefix = [] if uid == 0 else ["/usr/bin/sudo", "-n"]
        return prefix + ["/usr/bin/env", "TMPDIR=/private/tmp"]
    raise RuntimeError("Foreign-owner acceptance requires a root Linux container or a positively identified macOS VM; never elevate on the personal host.")


def main():
    model = ""
    if sys.platform == "darwin":
        model = subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.model"], text=True, timeout=10).strip()
    prefix = privilege_prefix(sys.platform, os.geteuid(), Path("/.dockerenv").is_file(), model)
    # Build as the ordinary CI user. Elevation applies only to this exact test.
    built = subprocess.run(["cargo", "test", "--locked", "-p", "harness-core", "--lib", "--no-run", "--message-format=json"],
                           stdout=subprocess.PIPE, text=True, check=True, timeout=1800)
    executables = set()
    for line in built.stdout.splitlines():
        item = json.loads(line)
        if item.get("reason") == "compiler-artifact" and item.get("target", {}).get("name") == "harness_core" and item.get("profile", {}).get("test") and item.get("executable"):
            executables.add(str(Path(item["executable"]).resolve(strict=True)))
    if len(executables) != 1:
        raise RuntimeError("Expected exactly one compiled harness-core library test binary.")
    executable = executables.pop()
    listed = subprocess.check_output([executable, CASE, "--ignored", "--exact", "--list"], text=True, timeout=30)
    if [line for line in listed.splitlines() if line.endswith(": test")] != [CASE + ": test"]:
        raise RuntimeError("Exact foreign-owner regression discovery failed.")
    result = subprocess.run(prefix + [executable, CASE, "--ignored", "--exact", "--nocapture"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
    print(result.stdout, end="", flush=True)
    if result.returncode or "test result: ok. 1 passed; 0 failed; 0 ignored;" not in result.stdout or f"test {CASE} ... ok" not in result.stdout:
        raise RuntimeError("The real distinct-UID regression did not pass exactly once.")


if __name__ == "__main__":
    main()
