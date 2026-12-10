"""Frozen repair curriculum, verified terminal rewards, group-relative QLoRA."""

import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time

from ..core import ROOT, advantages, read_json, write_json
from ..run import check_memory
from .benchmark import VERSION, instances, source, validate_report
from .grade import grade
from .provenance import verify_episode


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(part)
    return digest.hexdigest()


def code_hashes():
    names = [
        "core.py",
        "mini_rollout.py",
        "model.py",
        "precision.py",
        "frozen_base.py",
        "sdpa_compat.py",
        "worker.py",
        "run.py",
        "harbor_agent.py",
        "harbor_environment.py",
        "evaluation_stats.py",
        "runtime.py",
        "configure.py",
    ]
    paths = [ROOT / "rlvr" / name for name in names] + sorted((ROOT / "rlvr/repair").glob("*.py"))
    return {str(p.relative_to(ROOT)): file_hash(p) for p in paths}


def pin_base(cfg):
    """Bind the immutable image and actual NF4 files before an experiment."""
    cfg = dict(cfg)
    import importlib.metadata as md

    identity = dict(
        model=cfg["model"],
        revision=cfg["revision"],
        torch=md.version("torch"),
        bitsandbytes=md.version("bitsandbytes"),
        transformers=md.version("transformers"),
        quantization="nf4-double-bfloat16-v1",
    )
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    cache = Path.home() / ".cache/rlvr/nf4" / key
    if read_json(cache / "rlvr-base.json") != identity:
        raise ValueError("Frozen base cache identity mismatch")
    cfg["expected_base_identity"] = identity
    image = subprocess.check_output(
        ["docker", "image", "inspect", cfg["agent_image"], "--format", "{{.Id}}"], text=True
    ).strip()
    if image != cfg["agent_image"]:
        raise ValueError("Use an immutable image ID")
    files = {str(p): file_hash(p) for p in sorted(cache.iterdir()) if p.is_file()}
    return cfg, identity, files


def freeze(config, output, pilot):
    cfg = read_json(config)
    if cfg.get("calibration_only"):
        raise ValueError("Difficulty calibration has no frozen training/evaluation split")
    if cfg.get("environment_suite"):
        raise ValueError("Use the qualified-environment experiment handoff")
    summary = read_json(Path(pilot) / "summary.json")
    if not summary["useful_signal"]:
        raise ValueError("Legacy pilot has no useful reward variation; redesign before training")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    cfg, identity, base_files = pin_base(cfg)
    write_json(output / "config.json", cfg)
    by_task = {task: [s for s in instances("train") if s["task"] == task] for task in cfg["tasks"]}
    groups = []
    for step in range(cfg["steps"]):
        task = cfg["tasks"][step % len(cfg["tasks"])]
        spec = by_task[task][(step // len(cfg["tasks"])) % len(by_task[task])]
        groups.append(
            dict(
                step=step,
                instance=spec,
                input_seed=31000000 + step * 104729,
                generation_seeds=[
                    41000000 + step * 100003 + i * 1009 for i in range(cfg["group_size"])
                ],
            )
        )
    entries = []
    for si, spec in enumerate(instances("test")):
        for repeat in range(3):
            order = ["base", "rl"] if (si + repeat) % 2 == 0 else ["rl", "base"]
            for policy_name in order:
                entries.append(
                    dict(
                        instance=spec,
                        repeat=repeat,
                        policy=policy_name,
                        generation_seed=510000000 + si * 100003 + repeat * 1009,
                        input_seed=710000000 + si * 104729 + repeat * 1009,
                    )
                )
    manifest = dict(
        version=VERSION,
        created_at=time.time(),
        config=cfg,
        code_hashes=code_hashes(),
        pilot_path=str(Path(pilot).resolve()),
        pilot_summary=summary,
        checkpoint_selection=f"last verified RL update at fixed {cfg['steps']}-group budget or {cfg['zero_variance_patience']} consecutive zero-variance groups",
        base_cache_files=base_files,
        base_identity=identity,
        mini_version=importlib.metadata.version("mini-swe-agent"),
        program_hashes={
            s["id"]: hashlib.sha256(source(s).encode()).hexdigest()
            for split in ("pilot", "train", "test")
            for s in instances(split)
        },
        training_groups=groups,
        evaluation_entries=entries,
        max_infrastructure_attempts=2,
        primary_metric="Equal-task mean of equally weighted input-family correctness",
        uncertainty="Paired task-stratified bootstrap, resampling program variants with all 3 repeats together",
    )
    write_json(output / "manifest.json", manifest)
    return manifest


def check_frozen(output, manifest, runtime=True):
    if code_hashes() != manifest["code_hashes"]:
        raise ValueError("Code changed after repair protocol freeze")
    if read_json(Path(output) / "config.json") != manifest["config"]:
        raise ValueError("Frozen policy configuration changed")
    if runtime and importlib.metadata.version("mini-swe-agent") != manifest["mini_version"]:
        raise ValueError("Mini version changed")


def train(output):
    output = Path(output).resolve()
    manifest = read_json(output / "manifest.json")
    cfg = manifest["config"]
    check_frozen(output, manifest)
    state = dict(
        status="running",
        phase="rollout",
        updates=0,
        next_step=0,
        adapter=None,
        zero_variance_groups=0,
    )
    if (output / "state.json").exists():
        state = read_json(output / "state.json")
    if state["status"] not in ("running", "interrupted"):
        raise ValueError("Training run is already terminal")
    write_json(output / "state.json", state)
    for entry in manifest["training_groups"][state["next_step"] :]:
        check_frozen(output, manifest)
        spec, step = entry["instance"], entry["step"]
        directory = output / f"step-{step:04d}-{spec['task']}"
        directory.mkdir(exist_ok=True)
        write_json(directory / "instance.json", spec)
        group = dict(
            task=spec["task"],
            instance=spec,
            step=step,
            adapter=state["adapter"],
            complete=False,
            harness="mini-swe-agent",
            mini_version=cfg["mini_swe_agent_version"],
            reward_mode=VERSION,
            samples=[],
        )
        adapter_args = ["--adapter", state["adapter"]] if state["adapter"] else []
        for i, seed in enumerate(entry["generation_seeds"]):
            check_memory(cfg)
            state.update(
                phase="rollout", active_step=step, active_instance=spec["id"], active_candidate=i
            )
            write_json(output / "state.json", state)
            episode = directory / f"episode-{i:02d}"
            if not (episode / "sample.json").exists():
                if episode.exists():
                    raise RuntimeError("Interrupted episode preserved; inspect before resuming")
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "rlvr.repair.rollout",
                        "--config",
                        str(output / "config.json"),
                        "--spec",
                        str(directory / "instance.json"),
                        "--output",
                        str(episode),
                        "--seed",
                        str(seed),
                        *adapter_args,
                    ],
                    cwd=ROOT,
                    check=True,
                )
            sample = read_json(episode / "sample.json")
            verify_episode(
                sample, read_json(episode / "trajectory.json"), cfg, seed, state["adapter"]
            )
            candidate = sample["source"] or "// invalid artifact\n"
            state["phase"] = "grade"
            write_json(output / "state.json", state)
            report_path = episode / "verifier.json"
            if not report_path.exists():
                grade(cfg, candidate, spec, entry["input_seed"], report_path)
            report = read_json(report_path)
            sample["reward"] = validate_report(report, candidate, spec, entry["input_seed"])
            sample["verifier_report"] = str(report_path)
            group["samples"].append(sample)
            write_json(directory / "rollouts.json", group)
        group["complete"] = True
        write_json(directory / "rollouts.json", group)
        rewards = [s["reward"] for s in group["samples"]]
        if any(advantages(rewards)):
            state["phase"] = "update"
            write_json(output / "state.json", state)
            check_memory(cfg)
            checkpoint = directory / "adapter"
            if not (checkpoint / "metadata.json").exists():
                if checkpoint.exists():
                    raise RuntimeError("Incomplete adapter; inspect before resuming")
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "rlvr.worker",
                        "update",
                        "--config",
                        str(output / "config.json"),
                        "--group",
                        str(directory / "rollouts.json"),
                        "--output",
                        str(checkpoint),
                        *adapter_args,
                    ],
                    cwd=ROOT,
                    check=True,
                )
            metadata = read_json(checkpoint / "metadata.json")
            if (
                metadata["rewards"] != rewards
                or metadata["gradient_norm"] <= 0
                or metadata.get("kind")
            ):
                raise ValueError("Invalid RL checkpoint evidence")
            state.update(
                adapter=str(checkpoint), updates=state["updates"] + 1, zero_variance_groups=0
            )
        else:
            state["zero_variance_groups"] += 1
        state.update(next_step=step + 1, last_rewards=rewards, phase="between_groups")
        with (output / "metrics.jsonl").open("a") as log:
            log.write(
                json.dumps(
                    dict(step=step, instance=spec, rewards=rewards, updates=state["updates"])
                )
                + "\n"
            )
        print(dict(step=step, rewards=rewards, updates=state["updates"]), flush=True)
        if state["zero_variance_groups"] >= cfg["zero_variance_patience"]:
            state["status"] = "no_reward_variance"
            break
        write_json(output / "state.json", state)
    if state["status"] == "running":
        state["status"] = "completed_budget"
    write_json(output / "state.json", state)
    return state
