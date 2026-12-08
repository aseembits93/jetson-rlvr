import ast
from collections import Counter
import copy
import types
import unittest

from rlvr.core import ROOT, source_hash
from rlvr.family_rewards import catalog, score
from rlvr.rewards import components


def complete_report(task, passed_families=()):
    cases = catalog(task)
    rows = [
        dict(
            id=name,
            seed=900 + index + offset,
            passed=family in passed_families,
            policy_violation=False,
        )
        for index, (name, family) in enumerate(cases.items())
        for offset in (0, 104729)
    ]
    result = dict(
        task=task,
        seed=900,
        source_code="diagnostic fixture",
        source_sha256=source_hash("diagnostic fixture"),
        grading_protocol="full-deck-v1",
        reward_version="graded-v1",
        profile="full",
        status="failed",
        reward=0,
        submission_policy=dict(status="passed"),
        correctness=dict(
            passed=sum(row["passed"] for row in rows),
            total=len(rows),
            attempted=len(rows),
            complete=True,
        ),
        correctness_cases=rows,
        timing_complete=False,
        performance_gate=None,
    )
    return seal(result)


def seal(report):
    report["reward_components"] = components(report, report["task"])
    report["rlvr_reward"] = report["reward_components"]["R"]
    return report


def original_deck(task):
    """Load only the trusted case definitions, without requiring Torch or NumPy."""
    package = "deepselect_bench" if task == "deepselect-topk" else "contour_bench"
    path = ROOT / "tasks" / task / "tests" / package / "cases.py"
    tree = ast.parse(path.read_text(), filename=str(path))
    # All imports other than dataclasses are for make_input, which is not called.
    tree.body = [node for node in tree.body if not isinstance(node, ast.Import)]
    module = types.ModuleType("original_case_definitions")
    exec(compile(tree, str(path), "exec"), module.__dict__)
    return module.correctness_cases()


class FamilyScoreTests(unittest.TestCase):
    def test_catalog_matches_original_deck_including_seed_order(self):
        expected = {
            "deepselect-topk": {
                "contract_edges": 32,
                "production_shapes": 6,
                "production_distributions": 60,
            },
            "opencv-contours": {
                "micro_topologies": 512,
                "structure_and_edges": 48,
                "production_shapes": 18,
            },
        }
        for task, counts in expected.items():
            self.assertEqual(list(catalog(task)), [case.id for case in original_deck(task)])
            self.assertEqual(Counter(catalog(task).values()), counts)

    def test_large_and_small_families_have_equal_weight(self):
        for task in ("deepselect-topk", "opencv-contours"):
            for family in set(catalog(task).values()):
                result = score(complete_report(task, [family]), task)
                self.assertAlmostEqual(result["C_family"], 1 / 3)
                self.assertAlmostEqual(result["score"], 0.8 / 3)
                self.assertEqual(result["S"], 0)
                self.assertEqual(result["B"], 0)

    def test_balances_families_without_rewriting_training_reward(self):
        report = complete_report("opencv-contours", ["micro_topologies"])
        before = copy.deepcopy(report)
        result = score(report, "opencv-contours")
        self.assertAlmostEqual(result["training_reward"], 0.8 * 1024 / 1156)
        self.assertAlmostEqual(result["score"], 0.8 / 3)
        self.assertEqual(report, before)

    def test_all_correct_retains_speed_and_binary_gate(self):
        for task in ("deepselect-topk", "opencv-contours"):
            report = complete_report(task, set(catalog(task).values()))
            self.assertEqual(score(report, task)["score"], 0.8)
            key, threshold, count = (
                ("dense_geomean_speedup", 1.1, 5)
                if task == "deepselect-topk"
                else ("geomean_speedup", 1.2, 6)
            )
            gate = {
                key: threshold,
                "case_speedups": {str(i): threshold for i in range(count)},
                "passed": True,
                "family_speedups": {"sampler": threshold},
            }
            report.update(timing_complete=True, performance_gate=gate, reward=1, status="passed")
            self.assertAlmostEqual(score(seal(report), task)["score"], 1)
            gate["case_speedups"]["0"] = 0.25
            gate["passed"] = False
            report["reward"] = 0
            self.assertAlmostEqual(score(seal(report), task)["score"], 0.875)

    def test_policy_failure_zero_even_with_correct_cases(self):
        report = complete_report("opencv-contours", ["micro_topologies"])
        report["submission_policy"]["status"] = "failed"
        report["correctness_cases"][-1]["policy_violation"] = True
        result = score(seal(report), "opencv-contours")
        self.assertEqual(result["score"], 0)
        self.assertFalse(result["policy_eligible"])
        self.assertIsNotNone(result["C_family"])

    def test_unassessed_cases_are_not_reported_as_measured_accuracy(self):
        report = complete_report("deepselect-topk")
        report["submission_policy"]["status"] = "not_established"
        report["correctness_cases"] = report["correctness_cases"][:1]
        report["correctness"].update(complete=False, attempted=1)
        result = score(seal(report), "deepselect-topk")
        self.assertEqual(result["score"], 0)
        self.assertIsNone(result["C_family"])
        self.assertIsNone(result["C_raw"])
        self.assertTrue(all(row["rate"] is None for row in result["families"].values()))
        self.assertEqual(sum(row["assessed"] for row in result["families"].values()), 1)

    def test_invalid_or_inconsistent_reports_rejected(self):
        original = complete_report("deepselect-topk")
        for defect in (
            "missing",
            "duplicate",
            "unknown",
            "wrong_seed",
            "policy",
            "infra_row",
            "source",
            "reward",
            "passed_type",
            "attempted",
            "complete",
            "status",
        ):
            with self.subTest(defect=defect):
                report = copy.deepcopy(original)
                rows = report["correctness_cases"]
                if defect == "missing":
                    rows.pop()
                elif defect == "duplicate":
                    rows[-1] = rows[0].copy()
                elif defect == "unknown":
                    rows[0]["id"] = "extra-easy-case"
                elif defect == "wrong_seed":
                    rows[0]["seed"] += 1
                elif defect == "policy":
                    rows[0]["policy_violation"] = True
                elif defect == "infra_row":
                    rows[0]["error"] = "CUDA out of memory"
                elif defect == "source":
                    report["source_code"] += "changed"
                elif defect == "reward":
                    report["rlvr_reward"] = 1
                elif defect == "passed_type":
                    rows[0]["passed"] = 0
                elif defect == "attempted":
                    report["correctness"]["attempted"] -= 1
                elif defect == "complete":
                    report["correctness"]["complete"] = False
                elif defect == "status":
                    report["status"] = "infrastructure_error"
                with self.assertRaises(ValueError):
                    score(report, "deepselect-topk")


if __name__ == "__main__":
    unittest.main()
