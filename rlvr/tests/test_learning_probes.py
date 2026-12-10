import copy
import unittest
from rlvr.learning.metrics import compare_probe


class PairedProbeTests(unittest.TestCase):
    def test_rejects_changed_budget_seed_or_program(self):
        base = [
            dict(
                instance="one", input_seed=1, generation_seed=2, config_sha256="frozen", reward=0.5
            )
        ]
        for key in ("instance", "input_seed", "generation_seed", "config_sha256"):
            tuned = copy.deepcopy(base)
            tuned[0][key] = "changed"
            with self.assertRaisesRegex(ValueError, "not paired"):
                compare_probe(base, tuned)

    def test_reports_paired_gains_without_claiming_final_evaluation(self):
        base = [
            dict(instance=i, input_seed=i, generation_seed=i, config_sha256="same", reward=r)
            for i, r in enumerate((0.25, 0.5, 1))
        ]
        tuned = copy.deepcopy(base)
        for row, reward in zip(tuned, (0.75, 0.5, 0.75)):
            row["reward"] = reward
        result = compare_probe(base, tuned)
        self.assertEqual((result["wins"], result["ties"], result["losses"]), (1, 1, 1))
        self.assertAlmostEqual(result["difference"], 1 / 12)
        self.assertTrue(result["diagnostic_only"])
        with self.assertRaises(ValueError):
            compare_probe(base, tuned[:-1])


if __name__ == "__main__":
    unittest.main()
