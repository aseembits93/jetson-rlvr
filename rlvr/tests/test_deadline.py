from pathlib import Path
import subprocess
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    from minisweagent.exceptions import TimeExceeded
    from rlvr.mini_rollout import EpisodeEnvironment, LocalQLoRAModel

    HAVE_MINI = True
except ImportError:
    HAVE_MINI = False


@unittest.skipUnless(HAVE_MINI, "requires mini-swe-agent")
class EpisodeDeadlineTests(unittest.TestCase):
    def test_expired_query_budget_does_not_start_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            model = LocalQLoRAModel(
                {"agent_wall_time_seconds": 3600}, Path("config.json"), None, Path(directory), 123
            )
            model.deadline = time.monotonic() - 1
            with patch("rlvr.run.check_memory"), patch("rlvr.mini_rollout.subprocess.run") as run:
                with self.assertRaises(TimeExceeded):
                    model.query([])
                run.assert_not_called()

    def test_inference_timeout_is_an_episode_budget_outcome(self):
        with tempfile.TemporaryDirectory() as directory:
            model = LocalQLoRAModel(
                {"agent_wall_time_seconds": 3600}, Path("config.json"), None, Path(directory), 123
            )
            model.deadline = time.monotonic() + 7
            with (
                patch("rlvr.run.check_memory"),
                patch(
                    "rlvr.mini_rollout.subprocess.run",
                    side_effect=subprocess.TimeoutExpired("worker", 7),
                ) as run,
            ):
                with self.assertRaises(TimeExceeded):
                    model.query([])
                self.assertLessEqual(run.call_args.kwargs["timeout"], 7)
                self.assertEqual(model.turns, [])

    def test_container_start_cannot_extend_action_budget(self):
        env = EpisodeEnvironment.__new__(EpisodeEnvironment)
        env.container_id = None
        env.deadline = time.monotonic() + 10
        env.config = SimpleNamespace(env={}, interpreter=["bash", "-c"], timeout=180)

        def start():
            env.container_id = "diagnostic-fake"
            env.deadline = time.monotonic() - 1

        with (
            patch.object(env, "_start_container", side_effect=start),
            patch.object(env, "cleanup") as cleanup,
            patch("rlvr.mini_rollout.subprocess.run") as run,
        ):
            with self.assertRaises(TimeExceeded):
                env.execute({"command": "echo not-executed"})
            run.assert_not_called()
            cleanup.assert_called_once()
        env.container_id = None


if __name__ == "__main__":
    unittest.main()
