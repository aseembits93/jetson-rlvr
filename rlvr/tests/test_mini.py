"""Opt-in real mini-swe-agent + Docker integration; no model or reward involved."""

import importlib.util
import os
import subprocess
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(
    importlib.util.find_spec("minisweagent") and os.getenv("RLVR_DOCKER_TEST") == "1",
    "requires mini-swe-agent and RLVR_DOCKER_TEST=1 on Jetson",
)
class MiniIntegration(unittest.TestCase):
    def test_actual_agent_edit_observe_revise_submit(self):
        from rlvr.core import ROOT, load_config, read_json
        from rlvr.mini_rollout import LocalQLoRAModel, episode

        config_path = ROOT / "rlvr/configs/jetson.json"
        config = load_config(config_path)

        class ScriptedModel(LocalQLoRAModel):
            def query(self, history, **kwargs):
                scripts = [
                    "printf 'def topk(x,k): return 1\\n' > submission.py; cat submission.py",
                    "sed -i 's/return 1/return 2/' submission.py; python3 -c 'from submission import topk; assert topk(0,0)==2'; test ! -e /tests; test ! -e /var/run/docker.sock",
                    "python3 -c 'import torch; x=torch.ones(4, device=\"cuda\"); assert x.sum().item()==4; print(torch.cuda.get_device_name(0))'",
                    "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
                ]
                if self.turns:
                    assert history[-1]["role"] == "user"
                command = scripts[len(self.turns)]
                self.turns.append({"diagnostic_only": True})
                return dict(
                    role="assistant",
                    content=f"```bash\n{command}\n```",
                    extra={"actions": [{"command": command}], "cost": 0},
                )

        before = subprocess.check_output(["docker", "ps", "-q"], text=True)
        with tempfile.TemporaryDirectory() as temp:
            result = episode(
                config,
                config_path,
                "deepselect-topk",
                None,
                Path(temp) / "episode",
                42,
                model_factory=ScriptedModel,
            )
            self.assertEqual(result["exit_status"], "Submitted")
            self.assertEqual(result["source"], "def topk(x,k): return 2\n")
            trajectory = read_json(result["trajectory_path"])
            self.assertEqual(trajectory["trajectory_format"], "mini-swe-agent-1.1")
            self.assertEqual(trajectory["info"]["mini_version"], "2.4.6")
            self.assertEqual(
                len([m for m in trajectory["messages"] if m["role"] == "assistant"]), 4
            )
            observations = [m for m in trajectory["messages"][2:] if m["role"] == "user"]
            self.assertTrue(all(m["extra"]["returncode"] == 0 for m in observations))
        self.assertEqual(subprocess.check_output(["docker", "ps", "-q"], text=True), before)


if __name__ == "__main__":
    unittest.main()
