"""Run the authorized Jetson training -> frozen Harbor comparison sequentially.

Can attach to the already-running repaired training job. A fallback to the
larger Qwen Coder policy is based only on absence of training reward variance;
final evaluation seeds and outcomes never select a model or checkpoint.
"""

import argparse
from pathlib import Path
import subprocess
import sys
import time

from .core import ROOT, read_json, write_json


def execute(command, log):
    with log.open("a") as file:
        subprocess.run(command, cwd=ROOT, stdout=file, stderr=subprocess.STDOUT, check=True)


def pipeline(args):
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / "state.json"
    if state_path.exists() and read_json(state_path).get("status") == "cancelled_by_user":
        raise RuntimeError("This pipeline was cancelled by the user; use a new run directory")
    run = Path(args.training_run).resolve()
    write_json(
        state_path, dict(status="running", phase="waiting_for_training", training_run=str(run))
    )
    while read_json(run / "state.json")["status"] == "running":
        time.sleep(10)
    state = read_json(run / "state.json")
    if state["status"] == "failed":
        raise RuntimeError(f"Training infrastructure failed: {state.get('error')}")
    if state.get("updates", 0) == 0:
        if state["status"] not in ("no_reward_variance", "superseded_no_learning_signal"):
            raise RuntimeError("Training ended without a policy update")
        config = ROOT / "rlvr/configs/jetson-3b.json"
        write_json(
            state_path,
            dict(
                status="running",
                phase="validate_3b",
                reason="1.5B completed training groups produced no reward variance or optimizer updates",
            ),
        )
        smoke = output / "3b-optimizer-diagnostic"
        if not (smoke / "metadata.json").exists():
            execute(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "rlvr.worker",
                    "smoke",
                    "--config",
                    str(config),
                    "--tokens",
                    "7168",
                    "--output",
                    str(smoke),
                ],
                output / "3b-smoke.log",
            )
        run = output / "training-3b"
        write_json(state_path, dict(status="running", phase="training_3b", training_run=str(run)))
        previous = read_json(run / "state.json") if (run / "state.json").exists() else {}
        if previous.get("status") not in ("completed_budget", "no_reward_variance"):
            execute(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "rlvr.run",
                    "train",
                    "--config",
                    str(config),
                    "--output",
                    str(run),
                ],
                output / "3b-training.log",
            )
        state = read_json(run / "state.json")
    if state.get("updates", 0) < 1 or not state.get("adapter"):
        write_json(
            state_path,
            dict(
                status="no_learning_signal",
                training_run=str(run),
                reason="No real RL checkpoint; base-versus-RL evaluation cannot be represented as completed",
            ),
        )
        return
    write_json(state_path, dict(status="running", phase="freeze_evaluation", training_run=str(run)))
    tasks = output / "harbor-tasks"
    if not (tasks / "package-manifest.json").exists():
        image = subprocess.check_output(
            ["docker", "image", "inspect", "rlvr-grader:jetson", "--format", "{{.Id}}"], text=True
        ).strip()
        execute(
            [sys.executable, "-m", "rlvr.harbor_tasks", "--output", str(tasks), "--image", image],
            output / "evaluation.log",
        )
    evaluation = output / "evaluation"
    harbor_python = str(Path.home() / "harbor-venv/bin/python")
    if not (evaluation / "manifest.json").exists():
        execute(
            [
                harbor_python,
                "-m",
                "rlvr.harbor_eval",
                "init",
                "--training-run",
                str(run),
                "--tasks",
                str(tasks),
                "--output",
                str(evaluation),
            ],
            output / "evaluation.log",
        )
    write_json(
        state_path,
        dict(
            status="running",
            phase="harbor_evaluation",
            training_run=str(run),
            evaluation=str(evaluation),
        ),
    )
    execute(
        [harbor_python, "-u", "-m", "rlvr.harbor_eval", "run", "--output", str(evaluation)],
        output / "evaluation.log",
    )
    write_json(
        state_path,
        dict(
            status="complete",
            training_run=str(run),
            evaluation=str(evaluation),
            result=read_json(evaluation / "summary.json")["primary"],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-run", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        pipeline(args)
    except Exception as error:
        path = Path(args.output) / "state.json"
        state = read_json(path) if path.exists() else {}
        if state.get("status") != "cancelled_by_user":
            write_json(
                path, {**state, "status": "failed", "error": f"{type(error).__name__}: {error}"}
            )
        raise
