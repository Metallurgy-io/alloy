#!/usr/bin/env python3
"""Fail closed unless this exact main commit completed full qualification."""
import argparse
import json
import re
import subprocess
from pathlib import Path

REQUIRED = {
    "cli", "linux-foundation", "linux-reproducibility",
    "linux-engine-and-native", "linux-core-and-acceptance", "linux-arm64",
    "approval-storage-linux-arm64", "mac-pr-native-isolated",
    "mac-installed-package", "release-qualified",
}


def verify(run, jobs, candidate, repository):
    if not re.fullmatch(r"[0-9a-f]{40}", candidate):
        raise ValueError("A full immutable candidate SHA is required")
    if run.get("repository", {}).get("full_name") != repository:
        raise ValueError("Qualification belongs to a different repository")
    if run.get("head_sha") != candidate or run.get("head_branch") != "main":
        raise ValueError("Qualification must match this exact main candidate")
    if run.get("path") != ".github/workflows/qualification.yaml":
        raise ValueError("Wrong qualification workflow")
    if run.get("event") not in ("push", "workflow_dispatch"):
        raise ValueError("Pull-request or untrusted qualification is not accepted")
    if run.get("status") != "completed" or run.get("conclusion") != "success":
        raise ValueError("Full qualification has not completed successfully")
    entries = jobs.get("jobs", [])
    if jobs.get("total_count") != len(entries):
        raise ValueError("Incomplete job inventory")
    names = [job.get("name") for job in entries]
    if len(set(names)) != len(names) or not REQUIRED.issubset(names):
        raise ValueError("Missing or ambiguous required qualification jobs")
    for job in entries:
        if job.get("status") != "completed" or job.get("conclusion") != "success":
            raise ValueError("Failed, skipped, cancelled or pending qualification job")
        if job.get("head_sha") != candidate or job.get("run_attempt") != run.get("run_attempt"):
            raise ValueError("Job candidate or attempt does not match qualification")
    return {"schema_version": 1, "candidate": candidate,
            "qualification_run_id": run["id"], "run_attempt": run["run_attempt"],
            "qualification_url": run["html_url"], "required_jobs": sorted(REQUIRED),
            "native_package_qualified": True,
            "physical_model_qualification": "separate operator requirement"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--run-id", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", args.repository) or args.run_id <= 0:
        parser.error("Invalid repository or qualification run ID")

    def api(suffix):
        return json.loads(subprocess.run(
            ["gh", "api", f"repos/{args.repository}/actions/runs/{args.run_id}{suffix}"],
            check=True, capture_output=True, text=True, timeout=30,
        ).stdout)

    result = verify(api(""), api("/jobs?filter=latest&per_page=100"),
                    args.candidate, args.repository)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(f"Release gate passed: {args.candidate} qualified by run {args.run_id}")


if __name__ == "__main__":
    main()
