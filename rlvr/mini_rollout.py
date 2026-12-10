"""Actual mini-swe-agent episodes with a local NF4/LoRA behavior policy.

This coordinator never loads CUDA or executes candidate code on the host. Each
model query runs in a separate process; each shell action runs in a fresh GPU
container. Only /app files survive between actions, so GPU memory cannot leak
from an agent command into the next model query.
"""

import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.docker import DockerEnvironment
from minisweagent.exceptions import FormatError, TimeExceeded
from minisweagent.models.utils.actions_text import format_observation_messages, parse_regex_actions

from .core import ROOT, read_json, write_json


def clip_output(value, limit):
    if len(value) <= limit:
        return value
    half = max(1, (limit - 50) // 2)
    return value[:half] + "\n[output truncated]\n" + value[-half:]


class EpisodeEnvironment(DockerEnvironment):
    """Mini's Docker environment, with synchronous cleanup and bounded output."""

    def __init__(self, workspace, config):
        self.output_limit = config["observation_char_limit"]
        self.workspace = Path(workspace).resolve()
        super().__init__(
            image=config.get("agent_image", "rlvr-grader:jetson"),
            cwd="/app",
            timeout=config["agent_command_timeout_seconds"],
            interpreter=["bash", "-c"],
            env={
                "HOME": "/app",
                "CUDA_HOME": "/usr/local/cuda",
                "TORCH_CUDA_ARCH_LIST": config.get("cuda_arch", "8.7"),
                "MAX_JOBS": "1",
                "OMP_NUM_THREADS": "2",
                "OPENBLAS_NUM_THREADS": "1",
                "TORCH_EXTENSIONS_DIR": "/app/.torch_extensions",
            },
            forward_env=[],
            run_args=[
                "--rm",
                "--init",
                "--network",
                "none",
                "--runtime",
                "nvidia",
                "-e",
                "NVIDIA_VISIBLE_DEVICES=all",
                "-e",
                "NVIDIA_DRIVER_CAPABILITIES=compute,utility",
                "--user",
                f"{os.getuid()}:{os.getgid()}",
                "--cap-drop",
                "ALL",
                "--security-opt",
                "no-new-privileges",
                "--read-only",
                "--tmpfs",
                "/tmp:rw,nosuid,size=1g",
                "--pids-limit",
                "256",
                "--memory",
                "6g",
                "--memory-swap",
                "6g",
                "--cpus",
                "4",
                "--shm-size",
                "512m",
                "-v",
                f"{self.workspace}:/app:rw",
            ],
        )

    def cleanup(self):
        if getattr(self, "container_id", None):
            result = subprocess.run(
                ["docker", "rm", "-f", self.container_id],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if result.returncode:
                raise RuntimeError(f"Cannot release agent container: {result.stderr}")
            self.container_id = None

    def execute(self, action, cwd="", *, timeout=None):
        remaining = getattr(self, "deadline", float("inf")) - time.monotonic()
        if remaining <= 0:
            raise TimeExceeded({"role": "user", "content": "Episode wall-time budget exhausted."})
        if self.container_id is None:
            self._start_container()
        command = ["docker", "exec", "-w", cwd or "/app"]
        for key, value in self.config.env.items():
            command += ["-e", f"{key}={value}"]
        command += [self.container_id, *self.config.interpreter, action.get("command", "")]

        def limit_log():
            resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))

        try:
            remaining = getattr(self, "deadline", float("inf")) - time.monotonic()
            if remaining <= 0:
                raise TimeExceeded(
                    {"role": "user", "content": "Episode wall-time budget exhausted."}
                )
            with tempfile.TemporaryFile() as log:
                try:
                    result = subprocess.run(
                        command,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=min(remaining, timeout or self.config.timeout),
                        preexec_fn=limit_log,
                    )
                    code, error = result.returncode, ""
                except subprocess.TimeoutExpired:
                    code, error = -1, "Command timed out; its container was stopped."
                log.seek(0)
                output = dict(
                    output=clip_output(
                        log.read(1024 * 1024).decode("utf-8", "replace"), self.output_limit
                    ),
                    returncode=code,
                    exception_info=error,
                )
        finally:
            # Includes background grandchildren and their CUDA contexts.
            self.cleanup()
        self._check_finished(output)
        return output


class LocalQLoRAModel:
    def __init__(self, config, config_path, adapter, directory, seed):
        self.config = config
        self.config_path = config_path
        self.adapter = adapter
        self.directory = directory
        self.seed = seed
        self.turns = []

    def get_template_vars(self, **kwargs):
        return {"model_name": self.config["model"], **kwargs}

    def serialize(self):
        metadata = {
            "model_name": self.config["model"],
            "revision": self.config["revision"],
            "adapter": self.adapter,
            "model_class": "rlvr.mini_rollout.LocalQLoRAModel",
            "temperature": self.config["temperature"],
        }
        if "runtime_backend" in self.config:
            metadata["runtime_backend"] = self.config["runtime_backend"]
        if "collect_logprobs" in self.config:
            metadata["collect_logprobs"] = self.config["collect_logprobs"]
        if "policy_compute_dtype" in self.config:
            metadata["policy_compute_dtype"] = self.config["policy_compute_dtype"]
        if "repair_action_format" in self.config:
            metadata["repair_action_format"] = self.config["repair_action_format"]
        return {"info": {"config": {"model": metadata}}}

    def format_message(self, **kwargs):
        return kwargs

    def format_observation_messages(self, message, outputs, template_vars=None):
        return format_observation_messages(
            outputs,
            observation_template="Exit code: {{ output.returncode }}\n{{ output.exception_info }}\n{{ output.output }}",
        )

    def check_memory(self):
        from .run import check_memory

        check_memory(self.config)

    def generate_request(self, request_path, output_path, remaining):
        command = [
            sys.executable,
            "-u",
            "-m",
            "rlvr.worker",
            "turn",
            "--config",
            str(self.config_path),
            "--request",
            str(request_path),
            "--output",
            str(output_path),
        ]
        if self.adapter:
            command += ["--adapter", self.adapter]
        try:
            subprocess.run(
                command,
                cwd=ROOT,
                check=True,
                timeout=min(remaining, self.config["agent_wall_time_seconds"]),
            )
        except subprocess.TimeoutExpired as error:
            raise TimeExceeded(
                {"role": "user", "content": "Generation stopped at the episode wall-time budget."}
            ) from error

    def query(self, history, **kwargs):
        self.check_memory()
        index = len(self.turns)
        request_path = self.directory / f"turn-{index:02d}-request.json"
        output_path = self.directory / f"turn-{index:02d}.json"
        write_json(request_path, {"messages": history, "seed": self.seed + index})
        remaining = getattr(self, "deadline", float("inf")) - time.monotonic()
        if remaining <= 0:
            raise TimeExceeded({"role": "user", "content": "Episode wall-time budget exhausted."})
        self.generate_request(request_path, output_path, remaining)
        turn = read_json(output_path)
        self.turns.append(turn)
        message = self.format_message(
            role="assistant",
            content=turn["text"],
            extra={"cost": 0.0, "turn_record": str(output_path)},
        )
        try:
            message["extra"]["actions"] = parse_regex_actions(
                turn["text"],
                action_regex=r"```(?:bash|mswea_bash_command)[ \t]*\n(.*?)\n```",
                format_error_template="{{ error }} Return exactly one complete ```bash code block. "
                "Use shorter commands if the previous response was cut off.",
            )
        except FormatError as error:
            # Retain malformed sampled assistant tokens in both trajectory and loss.
            raise FormatError(message, *error.messages) from error
        return message


def episode(
    config,
    config_path,
    task,
    adapter,
    directory,
    seed,
    model_factory=LocalQLoRAModel,
    repair_spec=None,
):
    if (
        config.get("runtime_backend") in ("persistent-v1", "resident-train-v1")
        and model_factory is LocalQLoRAModel
    ):
        raise ValueError("Persistent provenance requires an actual persistent model factory")
    directory.mkdir(parents=True, exist_ok=False)
    workspace = directory / "workspace"
    workspace.mkdir(mode=0o700)
    if repair_spec is None or repair_spec["task"] != task:
        raise ValueError("A matching explicit CUDA repair spec is required")
    from .repair.benchmark import prepare_workspace, prompt as repair_prompt

    prepare_workspace(workspace, repair_spec)
    if config.get("repair_action_format") in ("short-patch-v1", "short-patch-eval-v1"):
        from functools import partial
        from .learning.short_patch import prepare, prompt as short_prompt

        allow = config["repair_action_format"] == "short-patch-eval-v1"
        prepare(workspace, repair_spec, allow_evaluation=allow)
        repair_prompt = partial(short_prompt, allow_evaluation=allow)
    model = model_factory(config, config_path, adapter, directory, seed)
    environment = EpisodeEnvironment(workspace, config)
    model.deadline = environment.deadline = time.monotonic() + config["agent_wall_time_seconds"]
    prompt = repair_prompt(repair_spec)
    agent = DefaultAgent(
        model,
        environment,
        system_template=prompt[0]["content"],
        instance_template="{{ task }}",
        step_limit=config["agent_step_limit"],
        cost_limit=0,
        wall_time_limit_seconds=config["agent_wall_time_seconds"],
        max_consecutive_format_errors=3,
        output_path=directory / "trajectory.json",
    )
    try:
        result = agent.run(task=prompt[1]["content"])
    finally:
        environment.cleanup()
    sample = dict(
        turns=model.turns,
        exit_status=result["exit_status"],
        trajectory_path=str(directory / "trajectory.json"),
    )
    try:
        from .repair.benchmark import read_source

        sample["source"] = read_source(workspace / "submission.cu")
        sample["instance"] = repair_spec
    except (OSError, ValueError, SyntaxError, UnicodeError) as error:
        sample.update(source=None, extraction_error=str(error), reward=0)
    write_json(directory / "sample.json", sample)
    return sample


if __name__ == "__main__":
    from .repair.rollout import main

    main()
