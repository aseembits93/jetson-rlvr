"""A public package diagnostic must not be mistaken for base calibration."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rlvr.core import ROOT, load_config
from rlvr.release_check import diagnostic_config
from rlvr.repair import rollout
from rlvr import worker


class ReleaseCheck(unittest.TestCase):
    def test_full_budget_optimizer_command_accepts_completion_budget(self):
        argv = [
            "worker",
            "smoke",
            "--tokens",
            "5120",
            "--completion-tokens",
            "1024",
            "--output",
            "unused-diagnostic-output",
        ]
        with patch("sys.argv", argv), patch.object(worker, "smoke") as smoke:
            worker.main()
        args, config = smoke.call_args.args
        self.assertEqual(args.tokens, 5120)
        self.assertEqual(args.completion_tokens, config["max_new_tokens"])
        self.assertTrue(args.config.endswith("jetson-repair.json"))

    def test_public_episode_has_an_isolated_config(self):
        original = ROOT / "rlvr/configs/jetson-repair.json"
        original_bytes = original.read_bytes()
        spec = ROOT / "tasks/masked-row-argmax/instance.json"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            config_path, config = diagnostic_config(original, output)

            def launch(path):
                argv = [
                    "rollout",
                    "--config",
                    str(path),
                    "--spec",
                    str(spec),
                    "--output",
                    str(output / "episode"),
                    "--seed",
                    "20261208",
                ]
                with patch("sys.argv", argv), patch.object(rollout, "episode") as episode:
                    rollout.main()
                    return episode

            # Keep the existing calibration split protection active.
            with self.assertRaisesRegex(ValueError, "Calibration cannot query"):
                launch(original)
            episode = launch(config_path)
            episode.assert_called_once()
            self.assertIsNone(episode.call_args.args[3])  # No synthetic adapter.
            self.assertEqual(episode.call_args.kwargs["repair_spec"]["split"], "train")
            self.assertEqual(original.read_bytes(), original_bytes)
            self.assertEqual(
                {
                    k: v
                    for k, v in config.items()
                    if k not in ("calibration_only", "environment_suite", "diagnostic_only")
                },
                {k: v for k, v in load_config(original).items() if k != "calibration_only"},
            )


if __name__ == "__main__":
    unittest.main()
