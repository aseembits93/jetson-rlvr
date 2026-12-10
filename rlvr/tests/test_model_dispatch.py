"""Real harness queries must dispatch through the already admitted model pool."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from rlvr.learning.resident import ResidentModel
from rlvr.learning.runtime import PersistentModel
from rlvr.mini_rollout import LocalQLoRAModel


class ModelDispatchTests(unittest.TestCase):
    def test_resident_queries_use_existing_pool_without_cold_load(self):
        for model_type in (PersistentModel, ResidentModel):
            with self.subTest(model_type=model_type.__name__), tempfile.TemporaryDirectory() as d:
                pool = Mock()
                pool.process.is_alive.return_value = True
                turn = {"text": "```bash\necho diagnostic\n```"}
                pool.receive.return_value = {"result": dict(turn)}
                pool.rpc.return_value = dict(turn)
                model = model_type(
                    {"agent_wall_time_seconds": 10, "collect_logprobs": False},
                    Path("config.json"),
                    None,
                    Path(d),
                    123,
                    pool=pool,
                )
                with (
                    patch("rlvr.run.check_memory", side_effect=AssertionError("double admission")),
                    patch(
                        "rlvr.mini_rollout.subprocess.run", side_effect=AssertionError("cold load")
                    ),
                ):
                    message = model.query([{"role": "user", "content": "repair"}])
                self.assertEqual(message["content"], turn["text"])
                self.assertEqual(len(model.turns), 1)
                if model_type is ResidentModel:
                    pool.rpc.assert_called_once()
                    self.assertFalse(pool.rpc.call_args.kwargs["collect"])
                    request = pool.rpc.call_args.kwargs["request"]
                else:
                    pool.connection.send.assert_called_once()
                    request = pool.connection.send.call_args.args[0]
                self.assertEqual(request["seed"], 123)

    def test_dead_resident_is_rejected_before_query(self):
        with tempfile.TemporaryDirectory() as d:
            pool = Mock()
            pool.process.is_alive.return_value = False
            model = ResidentModel({}, Path("config.json"), None, Path(d), 123, pool=pool)
            with self.assertRaisesRegex(RuntimeError, "worker exited"):
                model.query([])
            pool.rpc.assert_not_called()

    def test_cold_query_still_requires_memory_admission(self):
        with tempfile.TemporaryDirectory() as d:
            model = LocalQLoRAModel({}, Path("config.json"), None, Path(d), 123)
            with (
                patch("rlvr.run.check_memory", side_effect=RuntimeError("insufficient memory")),
                patch("rlvr.mini_rollout.subprocess.run") as run,
            ):
                with self.assertRaisesRegex(RuntimeError, "insufficient memory"):
                    model.query([])
                run.assert_not_called()
