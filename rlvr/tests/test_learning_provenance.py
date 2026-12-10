import unittest
from rlvr.core import ROOT, read_json
from rlvr.repair.provenance import verify_episode
from rlvr.tests.test_repair_experiment import trajectory_fixture
from rlvr.worker import update


class EvaluationOnlyTests(unittest.TestCase):
    def test_eval_without_logprobs_requires_explicit_provenance(self):
        config = read_json(ROOT / "rlvr/configs/jetson-repair.json")
        config.update(collect_logprobs=False, runtime_backend="persistent-v1")
        sample, trajectory = trajectory_fixture(config, 123)
        trajectory["info"]["config"]["model"].update(
            collect_logprobs=False, runtime_backend="persistent-v1"
        )
        sample["turns"][0].update(old_logps=[], logprobs_collected=False)
        self.assertTrue(verify_episode(sample, trajectory, config, 123, None))
        sample["turns"][0]["logprobs_collected"] = True
        with self.assertRaises(ValueError):
            verify_episode(sample, trajectory, config, 123, None)

    def test_eval_configuration_cannot_update(self):
        with self.assertRaisesRegex(ValueError, "Evaluation-only"):
            update(None, {"collect_logprobs": False})

    def test_training_cannot_use_missing_behavior_probabilities(self):
        config = read_json(ROOT / "rlvr/configs/jetson-repair.json")
        sample, trajectory = trajectory_fixture(config, 123)
        sample["turns"][0]["old_logps"] = []
        with self.assertRaises(ValueError):
            verify_episode(sample, trajectory, config, 123, None)

    def test_policy_arithmetic_is_part_of_episode_provenance(self):
        config = read_json(ROOT / "rlvr/configs/jetson-repair.json")
        config["policy_compute_dtype"] = "float16"
        sample, trajectory = trajectory_fixture(config, 123)
        trajectory["info"]["config"]["model"]["policy_compute_dtype"] = "float16"
        self.assertTrue(verify_episode(sample, trajectory, config, 123, None))
        trajectory["info"]["config"]["model"]["policy_compute_dtype"] = "bfloat16"
        with self.assertRaises(ValueError):
            verify_episode(sample, trajectory, config, 123, None)


if __name__ == "__main__":
    unittest.main()
