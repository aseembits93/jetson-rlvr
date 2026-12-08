import copy
import unittest

from rlvr.evaluation_stats import interval
from rlvr.repair import difficulty, environments
from rlvr.repair.benchmark import FAMILIES, body, policy, source
from rlvr.repair.evaluate import summarize


class EnvironmentSplitTests(unittest.TestCase):
    def test_corruption_combinations_and_traversals_are_disjoint(self):
        seen = set()
        for split in environments.COMBINATIONS:
            combinations = {
                tuple(s["faults"]) for s in environments.instances(split, ("row-prefix-max",))
            }
            self.assertFalse(combinations & seen)
            seen |= combinations
        self.assertFalse(
            set(environments.TRAVERSALS["train"]) & set(environments.TRAVERSALS["test"])
        )
        self.assertFalse(
            set(environments.TRAVERSALS["development"]) & set(environments.TRAVERSALS["test"])
        )

    def test_all_declared_programs_preserve_policy_and_are_unique(self):
        for task in difficulty.TASKS:
            known = {body(spec) for spec in difficulty.instances((task,))}
            for split in environments.COMBINATIONS:
                for spec in environments.instances(split, (task,)):
                    self.assertNotIn(body(spec), known, spec)
                    known.add(body(spec))
                    self.assertTrue(policy(source(spec), spec)[0], spec)
                    self.assertTrue(policy(source(spec, True), spec)[0], spec)

    def test_spec_cannot_change_corruption_or_split_after_freeze(self):
        spec = environments.instances("test", ("row-prefix-max",))[0]
        for name, value in [
            ("faults", [0]),
            ("traversal", "linear"),
            ("split", "train"),
            ("id", "untracked"),
        ]:
            altered = {**spec, name: value}
            with self.assertRaises(ValueError):
                environments.body(altered)


class EnvironmentEvaluationTests(unittest.TestCase):
    def records(self, gain):
        result = []
        for spec in environments.instances("test", ("masked-row-argmax", "masked-cumsum")):
            for repeat in range(3):
                for policy_name in ("base", "rl"):
                    score = 0.2 + (gain * (spec["variant"] + 1) / 8 if policy_name == "rl" else 0)
                    result.append(
                        dict(
                            instance=spec,
                            repeat=repeat,
                            policy=policy_name,
                            reward=score,
                            fully_correct=False,
                            policy_valid=True,
                            turns=2,
                            input_seed=99,
                            generation_seed=repeat,
                            family_scores=dict.fromkeys(FAMILIES, score),
                        )
                    )
        return result

    def test_evaluation_accepts_new_contracts_and_counts_real_effects(self):
        rows = self.records(0.5)
        summary = summarize(rows, rows, comparison_family_size=3)
        self.assertEqual(set(summary["tasks"]), {"masked-row-argmax", "masked-cumsum"})
        self.assertAlmostEqual(summary["simultaneous_confidence"], 1 - 0.05 / 3)
        self.assertEqual(summary["environments_with_supported_gain"], 2)
        self.assertEqual(len(summary["tasks"]["masked-row-argmax"]["program_pair_differences"]), 8)
        tiny = self.records(0.01)
        self.assertEqual(summarize(tiny, tiny)["environments_with_supported_gain"], 0)

    def test_seed_and_program_mismatch_cannot_be_hidden_by_matching_row_keys(self):
        rows = self.records(0.5)
        for field in ("input_seed", "generation_seed", "instance"):
            measured = copy.deepcopy(rows)
            measured[0][field] = (
                {**measured[0]["instance"], "faults": [0]} if field == "instance" else 100
            )
            with self.assertRaises(ValueError):
                summarize(measured, rows)
        with self.assertRaises(ValueError):
            summarize(rows, rows, comparison_family_size=1)

    def test_simultaneous_intervals_are_wider_and_degenerate_samples_remain_unresolved(self):
        values = {"task": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]}
        ordinary = interval(values)
        simultaneous = interval(values, confidence=0.99)
        self.assertLessEqual(simultaneous[0], ordinary[0])
        self.assertGreaterEqual(simultaneous[1], ordinary[1])
        self.assertIsNone(interval({"task": [0.1] * 8}, confidence=0.99))


if __name__ == "__main__":
    unittest.main()
