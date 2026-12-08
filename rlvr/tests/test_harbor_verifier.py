import tempfile
import unittest
from pathlib import Path

from rlvr.core import write_json
from rlvr.harbor_verifier import invalid_artifact, publish
from rlvr.tests.test_family_rewards import complete_report


class HarborRewardTests(unittest.TestCase):
    def test_reward_file_contains_family_score_not_original_binary(self):
        report = complete_report("opencv-contours", ["production_shapes"])
        with tempfile.TemporaryDirectory() as path:
            logs = Path(path)
            write_json(logs / "result.json", report)
            result = publish(report, "opencv-contours", logs)
            self.assertEqual(float((logs / "reward.txt").read_text()), result["score"])
            self.assertAlmostEqual(result["score"], 0.8 / 3)
            self.assertEqual(result["B"], 0)
            self.assertTrue((logs / "family-score.json").exists())
            with self.assertRaises(ValueError):
                publish(report, "opencv-contours", logs)

    def test_infrastructure_and_bad_ledgers_never_publish_zero(self):
        for broken in ("infrastructure", "incomplete"):
            report = complete_report("deepselect-topk")
            if broken == "infrastructure":
                report["status"] = "infrastructure_error"
            else:
                report["correctness_cases"].pop()
            with tempfile.TemporaryDirectory() as path:
                logs = Path(path)
                write_json(logs / "result.json", report)
                with self.assertRaises(ValueError):
                    publish(report, "deepselect-topk", logs)
                self.assertFalse((logs / "reward.txt").exists())

    def test_missing_candidate_is_an_explicit_invalid_artifact(self):
        report = invalid_artifact("deepselect-topk", 42, "Missing final file")
        with tempfile.TemporaryDirectory() as path:
            logs = Path(path)
            write_json(logs / "result.json", report)
            result = publish(report, "deepselect-topk", logs)
            self.assertEqual(result["score"], 0)
            self.assertIsNone(result["C_family"])
            self.assertFalse(report["artifact_valid"])


if __name__ == "__main__":
    unittest.main()
