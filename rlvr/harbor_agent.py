"""Harbor adapter for the same local mini-swe-agent loop used in training."""

import asyncio
import hashlib
import os
from pathlib import Path
import signal

from harbor.agents.base import BaseAgent

from .core import ROOT, load_config, read_json, write_json
from .runtime import policy_python as select_policy_python


class MiniQLoRAAgent(BaseAgent):
    @staticmethod
    def name():
        return "mini-swe-agent-jetson-qlora"

    def version(self):
        return "2.4.6+harbor-adapter-v1"

    def __init__(
        self,
        *,
        training_config,
        task_id,
        generation_seed,
        adapter=None,
        policy_python=None,
        repair_spec_path=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.config_path = Path(training_config).resolve()
        self.config = load_config(self.config_path)
        self.task_id = task_id
        self.seed = int(generation_seed)
        self.adapter = adapter
        self.policy_python = select_policy_python(self.config, policy_python)
        self.repair_spec_path = Path(repair_spec_path).resolve() if repair_spec_path else None

    async def setup(self, environment):
        pass

    async def run(self, instruction, environment, context):
        if self.repair_spec_path:
            from .repair.benchmark import instruction as repair_instruction

            spec = read_json(self.repair_spec_path)
            if self.config["reward_mode"] != "cuda-repair-v1" or spec["task"] != self.task_id:
                raise ValueError("Repair Harbor instance mismatch")
            expected = repair_instruction(spec)
        else:
            expected = (ROOT / "tasks" / self.task_id / "instruction.md").read_text()
        if instruction.strip() != expected.strip():
            raise ValueError("Harbor instruction differs from the frozen mini task")
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        episode_dir = self.logs_dir / "mini-episode"
        command = [
            self.policy_python,
            "-u",
            "-m",
            "rlvr.mini_rollout",
            "episode",
            "--config",
            str(self.config_path),
            "--task",
            self.task_id,
            "--seed",
            str(self.seed),
            "--output",
            str(episode_dir),
        ]
        if self.repair_spec_path:
            command = [
                self.policy_python,
                "-u",
                "-m",
                "rlvr.repair.rollout",
                "--config",
                str(self.config_path),
                "--spec",
                str(self.repair_spec_path),
                "--seed",
                str(self.seed),
                "--output",
                str(episode_dir),
            ]
        if self.adapter:
            command += ["--adapter", self.adapter]
        with (self.logs_dir / "mini-process.log").open("w") as log:
            process = await asyncio.create_subprocess_exec(
                *command,
                cwd=ROOT,
                stdout=log,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                code = await process.wait()
                if code:
                    raise RuntimeError(f"mini-swe-agent worker exited {code}; see mini-process.log")
            except BaseException:
                if process.returncode is None:
                    os.killpg(process.pid, signal.SIGINT)
                    try:
                        await asyncio.wait_for(process.wait(), 15)
                    except asyncio.TimeoutError:
                        os.killpg(process.pid, signal.SIGKILL)
                        await process.wait()
                raise
        sample = read_json(episode_dir / "sample.json")
        source = sample["source"]
        artifact_valid = source is not None
        if not artifact_valid:
            # Always grade every planned episode. This explicit invalid artifact
            # can only fail the protected policy check; preserve raw workspace.
            source = (
                "// invalid artifact\n"
                if self.repair_spec_path
                else "# Invalid final artifact: see mini-episode/sample.json\n"
            )
        suffix = "cu" if self.repair_spec_path else "py"
        submission = self.logs_dir / f"final-submission.{suffix}"
        submission.write_text(source)
        await environment.upload_file(
            source_path=submission, target_path=f"/app/submission.{suffix}"
        )
        context.n_input_tokens = sum(len(turn["prompt_ids"]) for turn in sample["turns"])
        context.n_output_tokens = sum(len(turn["completion_ids"]) for turn in sample["turns"])
        context.n_cache_tokens = 0
        context.cost_usd = 0
        context.metadata = dict(
            harness="mini-swe-agent",
            mini_version="2.4.6",
            generation_seed=self.seed,
            adapter=self.adapter,
            system_prompt_version=self.config.get("system_prompt_version", "v1"),
            artifact_valid=artifact_valid,
            exit_status=sample["exit_status"],
            config_sha256=hashlib.sha256(self.config_path.read_bytes()).hexdigest(),
            model=self.config["model"],
            revision=self.config["revision"],
            policy_budget={
                key: self.config[key]
                for key in (
                    "agent_step_limit",
                    "agent_wall_time_seconds",
                    "max_prompt_tokens",
                    "max_new_tokens",
                    "temperature",
                )
            },
        )
        write_json(self.logs_dir / "policy.json", context.metadata)


class DiagnosticArtifactAgent(BaseAgent):
    """Verifier integration controls only. Never used for model comparisons."""

    @staticmethod
    def name():
        return "diagnostic-artifact-only"

    def version(self):
        return "1"

    def __init__(self, *, submission, target="/app/submission.py", **kwargs):
        super().__init__(**kwargs)
        self.submission = Path(submission).resolve()
        self.target = target

    async def setup(self, environment):
        pass

    async def run(self, instruction, environment, context):
        await environment.upload_file(source_path=self.submission, target_path=self.target)
        context.metadata = {"diagnostic_only": True}
