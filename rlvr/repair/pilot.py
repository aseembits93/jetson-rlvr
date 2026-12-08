"""Development-only base pilot. No held-out model episodes or RL updates here."""

import argparse
from pathlib import Path
import subprocess
import sys

from ..core import ROOT, load_config, read_json, write_json
from ..runtime import require_frozen_image
from .benchmark import instances, source
from .grade import grade


def run(config_path, output):
    config = load_config(config_path)
    require_frozen_image(config)
    output = Path(output).resolve()
    output.mkdir(exist_ok=False, parents=True)
    write_json(output / "config.json", config)
    state = dict(status="running", phase="controls", completed=0, updates=0)
    write_json(output / "state.json", state)
    controls = []
    # All three oracle paths must pass; all three broken starters must fail at
    # least one check. These are diagnostics and never used for model training.
    for spec in instances("pilot")[::2]:
        for correct in (True, False):
            report = grade(
                config,
                source(spec, correct),
                spec,
                911,
                output / f"control-{spec['task']}-{correct}.json",
            )
            if (correct and report["reward"] != 1) or (not correct and report["reward"] == 1):
                raise RuntimeError("Repair verifier control failed")
            controls.append(dict(task=spec["task"], correct=correct, reward=report["reward"]))
    write_json(output / "controls.json", controls)
    rows = []
    for i, spec in enumerate(instances("pilot")):
        state.update(phase="base_pilot", active_instance=spec["id"])
        write_json(output / "state.json", state)
        spec_path = output / f"instance-{i}.json"
        write_json(spec_path, spec)
        episode = output / f"episode-{i:02d}"
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-m",
                "rlvr.repair.rollout",
                "--config",
                str(output / "config.json"),
                "--spec",
                str(spec_path),
                "--seed",
                str(120000 + i * 1009),
                "--output",
                str(episode),
            ],
            cwd=ROOT,
            check=True,
        )
        sample = read_json(episode / "sample.json")
        candidate = sample["source"] or "// invalid artifact\n"
        report = grade(config, candidate, spec, 220000 + i * 104729, episode / "verifier.json")
        rows.append(
            dict(
                instance=spec,
                reward=report["reward"],
                fully_correct=report["fully_correct"],
                turns=len(sample["turns"]),
                exit_status=sample["exit_status"],
                family_scores=report["family_scores"],
                policy_valid=report["policy_valid"],
            )
        )
        write_json(output / "episodes.json", rows)
        state["completed"] = len(rows)
        write_json(output / "state.json", state)
        print(rows[-1], flush=True)
    rewards = [r["reward"] for r in rows]
    # Predeclared feasibility gate, NOT an improvement claim. A mixed pilot may
    # proceed; ceiling/floor/constant scores require redesign before training.
    useful = len(set(rewards)) > 1 and 0.05 < sum(rewards) / len(rewards) < 0.95
    summary = dict(
        diagnostic_only=True,
        episodes=len(rows),
        mean_reward=sum(rewards) / len(rewards),
        full_correctness_rate=sum(r["fully_correct"] for r in rows) / len(rows),
        useful_signal=useful,
        rewards=rewards,
        mean_turns=sum(r["turns"] for r in rows) / len(rows),
    )
    write_json(output / "summary.json", summary)
    state.update(status="complete", phase="pilot_finished", summary=summary)
    write_json(output / "state.json", state)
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
