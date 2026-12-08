import unittest

from rlvr.evaluation_stats import interval, summarize, wilson


class PairedEvaluationTests(unittest.TestCase):
    def test_wilson_zero_success_does_not_imply_certain_failure(self):
        low, high = wilson(0, 20)
        self.assertAlmostEqual(low, 0)
        self.assertGreater(high, 0.1)
        self.assertLess(high, 0.2)

    def test_degenerate_bootstrap_is_unresolved(self):
        self.assertIsNone(interval({"a": [0] * 20, "b": [0] * 20}))

    def test_paired_task_macro_difference_and_complete_denominator(self):
        rows = []
        for task in ("a", "b"):
            for pair in range(20):
                for policy in ("base", "rl"):
                    value = (0.1 if policy == "base" else 0.2 + 0.001 * pair) if task == "a" else 0
                    rows.append(
                        dict(
                            task=task,
                            pair=pair,
                            policy=policy,
                            score=value,
                            artifact_valid=True,
                            policy_eligible=True,
                            C_raw=value,
                            B=0,
                            families={"f": dict(rate=value, assessed=2, total=2)},
                        )
                    )
        result = summarize(rows, ["a", "b"], 20)
        self.assertAlmostEqual(result["difference"], 0.05475)
        self.assertEqual(result["conclusion"], "supported_improvement")
        self.assertGreater(result["difference_ci95"][0], 0)
        self.assertEqual(result["tasks"]["b"]["difference"], 0)
        with self.assertRaises(ValueError):
            summarize(rows[:-1], ["a", "b"], 20)
        with self.assertRaises(ValueError):
            summarize(rows + [rows[0]], ["a", "b"], 20)


if __name__ == "__main__":
    unittest.main()
