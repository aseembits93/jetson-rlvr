import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rlvr.core import source_hash
from rlvr.verifier import InfrastructureError, run_container


class InfrastructureTests(unittest.TestCase):
    def grade_with_report(self, error=None, emit_report=True):
        with tempfile.TemporaryDirectory() as directory:
            source = "def topk(x, k): pass\n"
            submission = Path(directory) / "candidate.py"
            submission.write_text(source)
            output = Path(directory) / "result.json"

            def fake_container(command, **kwargs):
                if command[1] == "run":
                    mount = next(x for x in command if x.endswith(":/logs/verifier"))
                    if emit_report:
                        report = dict(
                            source_sha256=source_hash(source),
                            profile="full",
                            reward=0,
                            status="failed",
                            error=error,
                        )
                        (Path(mount.rsplit(":", 1)[0]) / "result.json").write_text(
                            json.dumps(report)
                        )
                    return subprocess.CompletedProcess(command, 1)
                return subprocess.CompletedProcess(command, 0)

            with patch("rlvr.verifier.subprocess.run", side_effect=fake_container):
                return run_container("deepselect-topk", submission, output, 42, 120)

    def test_real_candidate_failure_preserves_zero_reward(self):
        report = self.grade_with_report("AssertionError: wrong TopK membership")
        self.assertEqual(report["reward"], 0)

    def test_oom_is_not_a_negative_training_example(self):
        with self.assertRaises(InfrastructureError):
            self.grade_with_report("RuntimeError: CUDA out of memory")

    def test_missing_report_is_not_a_negative_training_example(self):
        with self.assertRaises(InfrastructureError):
            self.grade_with_report(emit_report=False)


if __name__ == "__main__":
    unittest.main()
