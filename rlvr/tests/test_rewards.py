import math
import unittest

from rlvr.core import advantages, source_hash, validate_report
from rlvr.rewards import components


def report(task="deepselect-topk", passed=98):
    total = 196 if task == "deepselect-topk" else 1156
    return dict(
        grading_protocol="full-deck-v1",
        reward_version="graded-v1",
        profile="full",
        source_sha256=source_hash("source"),
        status="failed",
        reward=0,
        submission_policy={"status": "passed"},
        correctness=dict(passed=passed, total=total, complete=True),
        correctness_cases=[
            dict(id=f"case-{i}", seed=42, passed=i % total < passed) for i in range(total)
        ],
        timing_complete=False,
        performance_gate=None,
    )


class GradedRewards(unittest.TestCase):
    def test_full_deck_fraction_and_policy_are_separate(self):
        r = report(passed=98)
        self.assertEqual(components(r, "deepselect-topk")["R"], 0.4)
        r["submission_policy"]["status"] = "failed"
        self.assertEqual(components(r, "deepselect-topk")["R"], 0)

    def test_prefix_count_cannot_be_a_reward(self):
        for field in ("complete", "ledger"):
            r = report()
            if field == "complete":
                r["correctness"]["complete"] = False
            else:
                r["correctness_cases"] = r["correctness_cases"][:100]
            with self.assertRaises(ValueError):
                components(r, "deepselect-topk")

    def test_speed_floors_and_original_binary_bonus(self):
        r = report(passed=196)
        r.update(
            timing_complete=True,
            status="passed",
            performance_gate={
                "dense_geomean_speedup": 1.1,
                "family_speedups": {"sampler": 1.1},
                "case_speedups": {str(i): 1.1 for i in range(5)},
                "passed": True,
            },
            reward=1,
        )
        self.assertAlmostEqual(components(r, "deepselect-topk")["R"], 1)
        r["performance_gate"]["case_speedups"]["0"] = 0.25
        r["performance_gate"]["passed"] = False
        r["reward"] = 0
        self.assertAlmostEqual(components(r, "deepselect-topk")["R"], 0.875)
        r["performance_gate"]["family_speedups"]["sampler"] = 0.2
        self.assertAlmostEqual(components(r, "deepselect-topk")["R"], 0.83)

    def test_contours_threshold_and_no_speed_credit_for_wrong_answers(self):
        r = report("opencv-contours", 1156)
        r.update(
            timing_complete=True,
            performance_gate={
                "geomean_speedup": 0.6,
                "case_speedups": {str(i): 0.6 for i in range(6)},
                "passed": False,
            },
        )
        self.assertAlmostEqual(components(r, "opencv-contours")["R"], 0.875)
        r["correctness"]["passed"] = 1155
        r["correctness_cases"][-1]["passed"] = False
        self.assertAlmostEqual(components(r, "opencv-contours")["R"], 0.8 * 1155 / 1156)

    def test_infrastructure_failure_aborts(self):
        for error in (
            "CUDA out of memory",
            "isolated execution failed: timed out",
            "No space left on device",
            "NVML_SUCCESS == r INTERNAL ASSERT FAILED at CUDACachingAllocator.cpp:1131",
        ):
            r = report()
            r["error"] = error
            with self.assertRaises(ValueError, msg=error):
                components(r, "deepselect-topk")

    def test_report_score_is_recomputed(self):
        r = report()
        r["reward_components"] = components(r, "deepselect-topk")
        r["rlvr_reward"] = 0.4
        self.assertEqual(validate_report(r, "source", "deepselect-topk", "graded-v1"), 0.4)
        r["rlvr_reward"] = 0.5
        with self.assertRaises(ValueError):
            validate_report(r, "source", "deepselect-topk", "graded-v1")

    def test_graded_advantages(self):
        values = advantages([0, 0.2, 0.4, 1])
        self.assertAlmostEqual(sum(values), 0)
        self.assertGreater(values[-1], 0)
        for bad in ([0, math.nan], [0, 1.01], [0, -0.1]):
            with self.assertRaises(ValueError):
                advantages(bad)


if __name__ == "__main__":
    unittest.main()
