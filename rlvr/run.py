"""CPU-only coordinator: generate -> protected grade -> update, one GPU phase at a time."""

import argparse
import fcntl
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

from .core import ROOT, advantages, load_config, read_json, source_hash, write_json
from .verifier import grade, preflight


def check_memory(config):
    if Path("/proc/meminfo").exists():
        fields = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        available = int(fields["MemAvailable"].split()[0]) / 1024**2
        if available < config["min_available_memory_gib"]:
            raise RuntimeError(
                f"Only {available:.2f} GiB available; need "
                f"{config['min_available_memory_gib']} GiB before loading"
            )


def worker(command, config_path, output, *extra):
    module = "rlvr.mini_rollout" if command == "generate" else "rlvr.worker"
    subprocess.run(
        [
            sys.executable,
            "-u",
            "-m",
            module,
            command,
            "--config",
            str(config_path),
            "--output",
            str(output),
            *map(str, extra),
        ],
        cwd=ROOT,
        check=True,
    )


def train(args):
    config = load_config(args.config)
    run = Path(args.output).resolve()
    run.mkdir(parents=True, exist_ok=True)
    with (run / "run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        snapshot = run / "config.json"
        task_hashes = {
            task: source_hash((ROOT / "tasks" / task / "instruction.md").read_text())
            for task in config["tasks"]
        }
        if snapshot.exists():
            if read_json(snapshot) != config or read_json(run / "task_hashes.json") != task_hashes:
                raise ValueError("Config or task instructions changed; use a new output directory")
        else:
            write_json(snapshot, config)
            write_json(run / "task_hashes.json", task_hashes)
        state_path = run / "state.json"
        state = (
            read_json(state_path)
            if state_path.exists()
            else dict(next_step=0, adapter=None, zero_variance_groups=0, updates=0)
        )
        if state.get("status") in (
            "no_reward_variance",
            "superseded",
            "superseded_no_learning_signal",
            "cancelled_by_user",
        ):
            raise RuntimeError(
                "This run is stopped or superseded. Review its artifacts and use a new run directory."
            )
        state.update(status="running", phase="preflight")
        state.pop("error", None)
        write_json(state_path, state)
        args.owns_run = True
        # Check both real graders before any costly rollout. No insecure fallback.
        state["preflight_artifacts"] = preflight(config)
        for step in range(state["next_step"], config["steps"]):
            check_memory(config)
            task = config["tasks"][step % len(config["tasks"])]
            directory = run / f"step-{step:04d}-{task}"
            directory.mkdir(exist_ok=True)
            group_path = directory / "rollouts.json"
            adapter_args = ["--adapter", state["adapter"]] if state["adapter"] else []
            state.update(phase="rollout", active_task=task, active_step=step)
            write_json(state_path, state)
            if not group_path.exists() or not read_json(group_path)["complete"]:
                worker(
                    "generate", snapshot, group_path, "--task", task, "--step", step, *adapter_args
                )
            group = read_json(group_path)
            if (
                group["task"] != task
                or group["step"] != step
                or group["adapter"] != state["adapter"]
            ):
                raise ValueError("Rollout provenance mismatch")
            if group.get("reward_mode", "binary-v1") != config.get("reward_mode", "binary-v1"):
                raise ValueError("Rollout reward protocol differs from this run")
            for index, sample in enumerate(group["samples"]):
                state.update(phase="grade", active_candidate=index)
                write_json(state_path, state)
                if sample.get("source") is None:
                    sample["reward"] = 0  # Invalid syntax/output cannot be a valid submission.
                    sample["binary_reward"] = 0
                    continue
                submission = directory / f"candidate-{index}.py"
                submission.write_text(sample["source"])
                report_path = directory / f"verifier-{index}.json"
                if not report_path.exists():
                    grade(config, task, submission, report_path, config["seed"] + step * 104729)
                from .core import validate_report

                sample["reward"] = validate_report(
                    read_json(report_path),
                    sample["source"],
                    task,
                    config.get("reward_mode", "binary-v1"),
                )
                sample["binary_reward"] = read_json(report_path)["reward"]
                sample["reward_components"] = read_json(report_path).get("reward_components")
                sample["verifier_report"] = str(report_path)
                write_json(group_path, group)
            write_json(group_path, group)
            rewards = [sample["reward"] for sample in group["samples"]]
            if any(advantages(rewards)):
                state["phase"] = "update"
                write_json(state_path, state)
                check_memory(config)
                checkpoint_path = directory / "adapter"
                if not (checkpoint_path / "metadata.json").exists():
                    if checkpoint_path.exists():
                        raise RuntimeError(
                            "Incomplete adapter checkpoint; inspect it before resuming"
                        )
                    worker(
                        "update", snapshot, checkpoint_path, "--group", group_path, *adapter_args
                    )
                state.update(
                    adapter=str(checkpoint_path),
                    zero_variance_groups=0,
                    updates=state["updates"] + 1,
                )
            else:
                state["zero_variance_groups"] += 1
            state.update(
                next_step=step + 1, last_rewards=rewards, status="running", phase="between_groups"
            )
            record = dict(
                step=step,
                task=task,
                rewards=rewards,
                updates=state["updates"],
                adapter=state["adapter"],
                time=time.time(),
                reward_mode=config.get("reward_mode", "binary-v1"),
                binary_rewards=[sample.get("binary_reward", 0) for sample in group["samples"]],
            )
            with (run / "metrics.jsonl").open("a") as log:
                log.write(json.dumps(record) + "\n")
            if state["zero_variance_groups"] >= config["zero_variance_patience"]:
                state["status"] = "no_reward_variance"
                write_json(state_path, state)
                print(
                    "Stopped: identical rewards in consecutive groups; no GRPO learning signal.",
                    flush=True,
                )
                return
            write_json(state_path, state)
            print(record, flush=True)
        state["status"] = "completed_budget"
        write_json(state_path, state)


def doctor(args):
    import importlib.metadata as metadata
    import torch
    import bitsandbytes as bnb

    result = dict(
        platform=platform.platform(),
        python=platform.python_version(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        bitsandbytes=bnb.__version__,
        cuda_available=torch.cuda.is_available(),
    )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA PyTorch unavailable")
    result["gpu"] = torch.cuda.get_device_name(0)
    result["capability"] = list(torch.cuda.get_device_capability(0))
    layer = bnb.nn.Linear4bit(
        64, 32, quant_type="nf4", compress_statistics=True, compute_dtype=torch.bfloat16
    ).cuda()
    x = torch.randn(2, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    layer(x).sum().backward()
    result["nf4_backward"] = bool(torch.isfinite(x.grad).all() and x.grad.norm() > 0)
    if not result["nf4_backward"]:
        raise RuntimeError("NF4 backward failed")
    docker = subprocess.run(["docker", "info"], text=True, capture_output=True)
    result["docker_access"] = docker.returncode == 0
    result["docker_error"] = docker.stderr[-1000:] if docker.returncode else None
    result["packages"] = {
        p: metadata.version(p) for p in ("transformers", "peft", "accelerate", "numpy")
    }
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["train", "doctor", "preflight"])
    parser.add_argument("--config", default=str(ROOT / "rlvr/configs/jetson.json"))
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.command == "preflight":
        preflight(load_config(args.config))
    elif args.command == "doctor":
        doctor(args)
    else:
        if not args.output:
            parser.error("train requires --output")
        try:
            train(args)
        except BaseException as error:
            state_path = Path(args.output).resolve() / "state.json"
            if getattr(args, "owns_run", False) and state_path.exists():
                state = read_json(state_path)
                if state.get("status") == "running":
                    state.update(status="failed", error=f"{type(error).__name__}: {error}")
                    write_json(state_path, state)
            raise


if __name__ == "__main__":
    main()
