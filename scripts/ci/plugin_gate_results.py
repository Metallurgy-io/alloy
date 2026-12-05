"""Validate libtest gate evidence, including the separately executed root case."""
import re
from .foreign_owner_gate import CASE


def validate_test_log(name, text, privileged_text=""):
    summaries = re.findall(r"test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored", text)
    if not summaries or not any(int(passed) > 0 for passed, _, _ in summaries):
        raise ValueError("No executed tests: " + name)
    if any(int(failed) for _, failed, _ in summaries):
        raise ValueError("Failed gate: " + name)
    ignored = sum(int(count) for _, _, count in summaries)
    if not ignored:
        return []
    ignored_names = re.findall(r"^test (\S+) \.\.\. ignored(?:, [^\n]*)?$", text, re.MULTILINE)
    privileged_summaries = re.findall(r"test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored", privileged_text)
    passed_names = re.findall(r"^test (\S+) \.\.\. ok$", privileged_text, re.MULTILINE)
    if (name == "all-targets.log" and ignored == 1 and ignored_names == [CASE]
            and privileged_summaries == [("1", "0", "0")] and passed_names == [CASE]):
        return [CASE]
    raise ValueError("Ignored gate lacks exact passing privileged evidence: " + name)
