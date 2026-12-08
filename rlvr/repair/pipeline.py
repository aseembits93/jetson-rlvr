"""Wait for development pilot, verify Harbor, freeze, train, evaluate. One GPU phase."""

import argparse
import fcntl
from pathlib import Path
import subprocess
import time

from ..core import ROOT, load_config, read_json, write_json
from ..runtime import harbor_python, require_frozen_image
from .benchmark import instances, source
from .grade import grade
from .train import freeze, train


def run(args):
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    pilot = Path(args.pilot).resolve()
    config = load_config(args.config)
    require_frozen_image(config)
    if read_json(pilot / "config.json") != config:
        raise ValueError("The pipeline must use exactly the pilot configuration")
    harbor_interpreter = harbor_python(config, args.harbor_python)
    state = dict(
        status="running",
        phase="waiting_for_base_pilot",
        pilot=str(pilot),
        training_run=str(output / "training"),
    )
    write_json(output / "state.json", state)
    with (ROOT / "artifacts/jetson-repair-gpu.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            pilot_state = read_json(pilot / "state.json")
            if pilot_state["status"] == "complete":
                break
            if pilot_state["status"] != "running":
                raise RuntimeError("Base pilot failed; preserve it for inspection")
            time.sleep(20)
        summary = read_json(pilot / "summary.json")
        state["pilot_summary"] = summary
        pilot_rows = read_json(pilot / "episodes.json")
        edited = any(
            (read_json(pilot / f"episode-{i:02d}" / "sample.json")["source"] or "")
            != source(row["instance"])
            for i, row in enumerate(pilot_rows)
        )
        if (
            not summary["useful_signal"]
            or not edited
            or not any(row["fully_correct"] for row in pilot_rows)
        ):
            state.update(
                status="needs_difficulty_revision",
                phase="pilot_finished",
                reason="Pilot needs reward variation, at least one actual edit and one fully correct repair, and a mean away from ceiling/floor. Training was not started.",
            )
            write_json(output / "state.json", state)
            return
        state["phase"] = "program_controls"
        write_json(output / "state.json", state)
        # Check every future buggy program plus held-out correct traversal. This
        # is oracle validation only: no held-out model generation or selection.
        controls = []
        for split in ("train", "test"):
            for spec in instances(split):
                report = grade(
                    config,
                    source(spec),
                    spec,
                    91827,
                    output / "controls" / f"{spec['id']}-broken.json",
                )
                if report["reward"] == 1:
                    raise RuntimeError(f"Non-buggy repair instance: {spec['id']}")
                controls.append(dict(instance=spec, reward=report["reward"], correct=False))
        for spec in instances("test")[::4]:
            report = grade(
                config,
                source(spec, True),
                spec,
                91827,
                output / "controls" / f"{spec['id']}-correct.json",
            )
            if report["reward"] != 1:
                raise RuntimeError("Held-out reference failed")
            controls.append(dict(instance=spec, reward=report["reward"], correct=True))
        write_json(output / "program-controls.json", controls)
        state["phase"] = "harbor_controls"
        write_json(output / "state.json", state)
        subprocess.run(
            [
                harbor_interpreter,
                "-u",
                "-m",
                "rlvr.repair.harbor",
                "--config",
                str(Path(args.config).resolve()),
                "--output",
                str(output / "harbor-controls"),
            ],
            cwd=ROOT,
            check=True,
        )
        freeze(args.config, output / "training", pilot)
        state["phase"] = "training"
        write_json(output / "state.json", state)
        trained = train(output / "training")
        if trained["updates"] == 0:
            state.update(
                status="no_learning_signal",
                phase="training_finished",
                reason="No verified reward variation produced an optimizer update; no RL comparison can be claimed.",
            )
            write_json(output / "state.json", state)
            return
        state["phase"] = "harbor_evaluation"
        write_json(output / "state.json", state)
        subprocess.run(
            [
                harbor_interpreter,
                "-u",
                "-m",
                "rlvr.repair.evaluate",
                "--training",
                str(output / "training"),
                "--output",
                str(output / "evaluation"),
            ],
            cwd=ROOT,
            check=True,
        )
        state.update(status="complete", phase="finished")
        write_json(output / "state.json", state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--pilot", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--harbor-python", help="Override the Harbor interpreter in the prepared config"
    )
    args = parser.parse_args()
    try:
        run(args)
    except BaseException as error:
        path = Path(args.output) / "state.json"
        if path.exists():
            state = read_json(path)
            state.update(status="failed", error=f"{type(error).__name__}: {error}")
            write_json(path, state)
        training = Path(args.output) / "training/state.json"
        if training.exists():
            state = read_json(training)
            if state["status"] == "running":
                state.update(status="failed", error=f"{type(error).__name__}: {error}")
                write_json(training, state)
        raise
