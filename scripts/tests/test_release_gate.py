import copy
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("release_gate", Path(__file__).parents[1] / "ci/release_gate.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)
SHA = "a" * 40
REPO = "Metallurgy-io/alloy"


class ReleaseGateTests(unittest.TestCase):
    def setUp(self):
        self.run = {"repository": {"full_name": REPO}, "head_sha": SHA,
                    "head_branch": "main", "path": ".github/workflows/qualification.yaml",
                    "event": "push", "status": "completed", "conclusion": "success",
                    "id": 123, "run_attempt": 2, "html_url": "https://github.com/example/run/123"}
        self.jobs = {"total_count": len(gate.REQUIRED), "jobs": [
            {"name": name, "head_sha": SHA, "run_attempt": 2,
             "status": "completed", "conclusion": "success"} for name in gate.REQUIRED]}

    def test_exact_completed_main_qualification_passes(self):
        self.assertTrue(gate.verify(self.run, self.jobs, SHA, REPO)["native_package_qualified"])

    def test_wrong_or_untrusted_run_is_rejected(self):
        for key, value in [("head_sha", "b" * 40), ("head_branch", "feature"),
                           ("path", ".github/workflows/ci.yaml"), ("event", "pull_request"),
                           ("status", "in_progress"), ("conclusion", "failure"),
                           ("repository", {"full_name": "other/repository"})]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                gate.verify({**self.run, key: value}, self.jobs, SHA, REPO)

    def test_every_required_job_must_be_present_and_successful(self):
        for name in gate.REQUIRED:
            for outcome in ("failure", "cancelled", "skipped", None):
                jobs = copy.deepcopy(self.jobs)
                next(j for j in jobs["jobs"] if j["name"] == name)["conclusion"] = outcome
                with self.subTest(name=name, outcome=outcome), self.assertRaises(ValueError):
                    gate.verify(self.run, jobs, SHA, REPO)
            jobs = copy.deepcopy(self.jobs)
            jobs["jobs"] = [j for j in jobs["jobs"] if j["name"] != name]
            jobs["total_count"] -= 1
            with self.assertRaises(ValueError):
                gate.verify(self.run, jobs, SHA, REPO)

    def test_partial_duplicate_stale_and_wrong_candidate_jobs_are_rejected(self):
        for mutation in (lambda j: j.update(total_count=100),
                         lambda j: j["jobs"].append(j["jobs"][0]),
                         lambda j: j["jobs"][0].update(run_attempt=1),
                         lambda j: j["jobs"][0].update(head_sha="b" * 40)):
            jobs = copy.deepcopy(self.jobs)
            mutation(jobs)
            with self.assertRaises(ValueError):
                gate.verify(self.run, jobs, SHA, REPO)
