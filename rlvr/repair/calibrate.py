"""Base-only difficulty screening, with repeated same-problem rollout groups.

Screen all candidates on variant 0. Independently confirm promising tasks on
variant 1. Never train, auto-start a pipeline, or query held-out model episodes.
"""

import argparse
import fcntl
import hashlib
from pathlib import Path
import subprocess
import sys
import time

from ..core import ROOT, load_config, read_json, write_json
from .benchmark import math_control_source, source
from .difficulty import SUITE, TASKS, instances
from .grade import grade


GATE = dict(
    version="within-instance-v2",
    repeats=4,
    minimum_reward_range=0.125,
    minimum_full_rate=0.25,
    maximum_full_rate=0.75,
    minimum_mean=0.10,
    maximum_mean=0.90,
    confirmation_variants=2,
)


def group_summary(rows):
    if len(rows) != GATE["repeats"]:
        raise ValueError("A calibration group needs exactly four completed attempts")
    if (
        len({row["instance"]["id"] for row in rows}) != 1
        or len({row["input_seed"] for row in rows}) != 1
    ):
        raise ValueError("Compare repeated attempts of the identical program and input deck")
    if len({row["generation_seed"] for row in rows}) != len(rows):
        raise ValueError("Repeated attempts require different generation seeds")
    rewards = [row["reward"] for row in rows]
    mean = sum(rewards) / len(rows)
    full = sum(row["fully_correct"] for row in rows) / len(rows)
    spread = max(rewards) - min(rewards)
    # Invalid syntax/edits are reported, but cannot qualify an otherwise solved
    # task for training: require correctness differences between valid artifacts.
    valid = [row["reward"] for row in rows if row["policy_valid"] and row["compiled"]]
    valid_spread = max(valid) - min(valid) if valid else 0.0
    useful = (
        GATE["minimum_full_rate"] <= full <= GATE["maximum_full_rate"]
        and GATE["minimum_mean"] <= mean <= GATE["maximum_mean"]
        and valid_spread >= GATE["minimum_reward_range"]
    )
    return dict(
        instance=rows[0]["instance"],
        rewards=rewards,
        mean_reward=mean,
        full_correctness_rate=full,
        reward_range=spread,
        valid_compiled_reward_range=valid_spread,
        policy_valid_rate=sum(r["policy_valid"] for r in rows) / len(rows),
        compiled_rate=sum(r["compiled"] for r in rows) / len(rows),
        mean_turns=sum(row["turns"] for row in rows) / len(rows),
        useful_signal=useful,
    )


def report(output, state, groups):
    lines = [
        "# Jetson repair difficulty calibration",
        "",
        f"Status: {state['status']}; phase: {state['phase']}. "
        f"Completed base episodes: {state['completed']}. Optimizer updates: 0.",
        "",
        "Same Qwen2.5-Coder-3B model, mini-swe-agent and four-action/token budgets.",
        "",
        "| Problem | Variant | Rewards (four attempts) | Fully correct | Candidate gate |",
        "|---|---:|---|---:|---|",
    ]
    for group in groups:
        lines.append(
            f"| {group['instance']['task']} | {group['instance']['variant']} | "
            f"{', '.join(f'{r:.3f}' for r in group['rewards'])} | "
            f"{group['full_correctness_rate']:.0%} | {'pass' if group['useful_signal'] else 'fail'} |"
        )
    lines += [
        "",
        "Each group uses the same program and private input seed, with four distinct generation seeds. "
        "Promising screening tasks require confirmation on another program variant. "
        "Only base-model development data are used; no RL improvement is claimed.",
        "",
        "All outcomes, including failures and rejected tasks, are retained. "
        "A separate training/evaluation split must be frozen before any RL run.",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n")


def run(config_path, output):
    config = load_config(config_path)
    if not config.get("calibration_only") or config.get("calibration_suite") not in (SUITE,):
        raise ValueError("Use the dedicated calibration-only configuration")
    if any(t not in TASKS for t in config["tasks"]):
        raise ValueError("Unknown difficulty candidate")
    output = Path(output).resolve()
    output.mkdir(exist_ok=False, parents=True)
    write_json(output / "config.json", config)
    planned = instances(config["tasks"], language_version=config.get("language_version"))
    offset = config.get("calibration_seed_offset", 0)
    if type(offset) is not int or offset < 0:
        raise ValueError("Expected a nonnegative integer calibration seed offset")
    write_json(
        output / "protocol.json",
        dict(
            suite=config["calibration_suite"],
            created_at=time.time(),
            gate=GATE,
            mode="base-only; screen variant 0, confirm qualifying tasks on variant 1",
            input_seed_rule="offset + 82000000 + task_index*104729 + variant*1009",
            generation_seed_rule="offset + 92000000 + task_index*100003 + variant*10007 + repeat*1009",
            config=config,
            instances=planned,
            code_hashes={
                str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted((ROOT / "rlvr/repair").glob("*.py"))
            },
            source_hashes={
                s["id"]: hashlib.sha256(source(s).encode()).hexdigest() for s in planned
            },
        ),
    )
    state = dict(status="running", phase="controls", completed=0, updates=0, groups_completed=0)
    write_json(output / "state.json", state)
    rows, groups, controls = [], [], []
    lock_path = Path(config.get("gpu_lock_path", ROOT / "artifacts/jetson-repair-gpu.lock"))
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if config.get("language_version") == "cuda-scalar-v2":
            control = grade(
                config,
                math_control_source(planned[0]),
                planned[0],
                offset + 84000000,
                output / "scalar-math-control.json",
            )
            if control["reward"] != 1:
                raise RuntimeError("Advertised CUDA scalar arithmetic failed its reference control")
        for variant in (0, 1):
            eligible = (
                config["tasks"]
                if variant == 0
                else [g["instance"]["task"] for g in groups if g["useful_signal"]]
            )
            for task in eligible:
                ti = config["tasks"].index(task)
                spec = next(s for s in planned if s["task"] == task and s["variant"] == variant)
                directory = output / spec["id"]
                directory.mkdir()
                write_json(directory / "instance.json", spec)
                state.update(phase="controls", active_instance=spec["id"])
                write_json(output / "state.json", state)
                for correct in (True, False):
                    measured = grade(
                        config,
                        source(spec, correct),
                        spec,
                        offset + 83000000 + ti * 104729 + variant,
                        directory / f"control-{correct}.json",
                    )
                    if (correct and measured["reward"] != 1) or (
                        not correct and measured["reward"] == 1
                    ):
                        raise RuntimeError("Calibration verifier control failed")
                    controls.append(dict(instance=spec, correct=correct, reward=measured["reward"]))
                write_json(output / "controls.json", controls)
                group = []
                for repeat in range(GATE["repeats"]):
                    generation_seed = (
                        offset + 92000000 + ti * 100003 + variant * 10007 + repeat * 1009
                    )
                    input_seed = offset + 82000000 + ti * 104729 + variant * 1009
                    state.update(
                        phase="screening" if variant == 0 else "confirmation", active_repeat=repeat
                    )
                    write_json(output / "state.json", state)
                    report(output, state, groups)
                    episode = directory / f"episode-{repeat:02d}"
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
                            "--seed",
                            str(generation_seed),
                            "--output",
                            str(episode),
                        ],
                        cwd=ROOT,
                        check=True,
                    )
                    sample = read_json(episode / "sample.json")
                    candidate = sample["source"] or "// invalid artifact\n"
                    measured = grade(config, candidate, spec, input_seed, episode / "verifier.json")
                    row = dict(
                        instance=spec,
                        repeat=repeat,
                        generation_seed=generation_seed,
                        input_seed=input_seed,
                        reward=measured["reward"],
                        fully_correct=measured["fully_correct"],
                        policy_valid=measured["policy_valid"],
                        compiled=measured.get("compiled", False),
                        family_scores=measured["family_scores"],
                        turns=len(sample["turns"]),
                        exit_status=sample["exit_status"],
                        edited=candidate != source(spec),
                        episode=str(episode),
                        artifact_sha256=measured["source_sha256"],
                    )
                    rows.append(row)
                    group.append(row)
                    write_json(output / "episodes.json", rows)
                    state["completed"] = len(rows)
                    write_json(output / "state.json", state)
                    print(row, flush=True)
                groups.append(group_summary(group))
                write_json(output / "groups.json", groups)
                state["groups_completed"] = len(groups)
                write_json(output / "state.json", state)
                report(output, state, groups)
        selected = [
            task
            for task in config["tasks"]
            if sum(g["instance"]["task"] == task and g["useful_signal"] for g in groups) == 2
        ]
        summary = dict(
            diagnostic_only=True,
            calibration_only=True,
            gate_version=GATE["version"],
            episodes=len(rows),
            groups=groups,
            selected_tasks=selected,
            useful_signal=bool(selected),
            mean_reward=sum(r["reward"] for r in rows) / len(rows),
            full_correctness_rate=sum(r["fully_correct"] for r in rows) / len(rows),
            next_step="Freeze separate training/evaluation programs before RL"
            if selected
            else "Revise candidates; none confirmed at moderate difficulty",
        )
        write_json(output / "summary.json", summary)
        state.update(status="complete", phase="calibration_finished", summary=summary)
        write_json(output / "state.json", state)
        report(output, state, groups)
        return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        run(args.config, args.output)
    except BaseException as error:
        path = Path(args.output) / "state.json"
        if path.exists():
            state = read_json(path)
            state.update(status="failed", error=f"{type(error).__name__}: {error}")
            write_json(path, state)
        raise
