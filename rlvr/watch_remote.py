"""Mirror a running Jetson pipeline's status and final Harbor report; no GPU work."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import subprocess
import time

from .core import read_json, write_json


REMOTE_READER = """
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
def read(path):
    return json.loads(path.read_text()) if path.exists() else None
pipeline = read(root / "state.json")
run = pathlib.Path(pipeline["training_run"]) if pipeline.get("training_run") else None
pilot = pathlib.Path(pipeline["pilot"]) if pipeline.get("pilot") else None
training = read(run / "state.json") if run else None
config = read(run / "config.json") if run else None
if config is None and pilot: config = read(pilot / "config.json")
evaluation = root / "evaluation"
report = evaluation / "report.md"
print(json.dumps(dict(
    pipeline=pipeline, training=training, config=config,
    pilot=read(pilot / "state.json") if pilot else None,
    completed_training_episodes=sum(1 for _ in run.glob("step-*/episode-*/sample.json")) if run else 0,
    metrics=[json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
            if run and (run / "metrics.jsonl").exists() else [],
    evaluation=read(evaluation / "state.json"),
    manifest=read(evaluation / "manifest.json"),
    summary=read(evaluation / "summary.json"),
    report=report.read_text() if report.exists() else None)))
"""


def render(snapshot):
    pipeline = snapshot["pipeline"]
    training = snapshot.get("training") or {}
    evaluation = snapshot.get("evaluation") or {}
    config = snapshot.get("config") or {}
    pilot = snapshot.get("pilot")
    planned = (
        evaluation.get("planned")
        or len((snapshot.get("manifest") or {}).get("entries", []))
        or (72 if config.get("reward_mode") == "cuda-repair-v1" else 96)
    )
    lines = [
        "# Jetson RLVR and Harbor status",
        "",
        f"Last confirmed: {snapshot['retrieved_at']}.",
        "",
        f"Pipeline: **{pipeline['status']}**; phase: **{pipeline.get('phase', 'finished')}**.",
        "",
        f"Model: `{config.get('model', 'not selected')}`.",
        f"Completed training episodes: **{snapshot['completed_training_episodes']}**. "
        f"Verified-reward optimizer updates: **{training.get('updates', 0)}**.",
        f"Training status: `{training.get('status', 'unknown')}`; "
        f"groups completed: {training.get('next_step', 0)}/{config.get('steps', '?')}.",
        "",
        f"Harbor comparison: **{evaluation.get('status', 'not started')}**; "
        f"completed episodes: {evaluation.get('completed', 0)}/{planned}.",
    ]
    if pilot:
        lines += [
            "",
            f"Base-model development pilot: **{pilot['status']}**; "
            f"completed episodes: {pilot.get('completed', 0)}/6.",
        ]
        if pilot.get("summary"):
            lines += [
                f"Pilot graded mean: {pilot['summary']['mean_reward']:.4f}; "
                f"fully correct: {pilot['summary']['full_correctness_rate']:.1%}. "
                "These are development observations, excluded from the final comparison."
            ]
    if training.get("last_rewards") is not None:
        lines += ["", f"Last training group rewards: `{training['last_rewards']}`."]
    for state in (pipeline, training):
        if state.get("error") or state.get("reason"):
            lines += ["", state.get("error") or state["reason"]]
    if snapshot.get("summary"):
        primary = snapshot["summary"]["primary"]
        lines += [
            "",
            f"Comparison outcome: **{primary['conclusion']}**. "
            f"Base: {primary['base']:.6f}; RL: {primary['rl']:.6f}.",
            "",
            "The completed report is in [report.md](report.md), with statistics in `summary.json`.",
        ]
    else:
        lines += [
            "",
            "No completed base-versus-RL result exists yet. An optimizer diagnostic is not task training.",
        ]
    lines += [
        "",
        f"Remote run: `{snapshot['host']}:{snapshot['remote_run']}`.",
        "This observer copies status only. It does not start, stop, retry, or score training/evaluation work.",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="jetson")
    parser.add_argument("--remote-run", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    identity = dict(host=args.host, remote_run=args.remote_run)
    if (output / "observer.json").exists() and read_json(output / "observer.json") != identity:
        raise ValueError("Use a different output directory for a different remote run")
    write_json(output / "observer.json", identity)
    command = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=2",
        args.host,
        shlex.join(["python3", "-c", REMOTE_READER, args.remote_run]),
    ]
    while True:
        try:
            response = subprocess.run(
                command, text=True, capture_output=True, timeout=60, check=True
            )
            snapshot = {
                **json.loads(response.stdout),
                **identity,
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
            }
            write_json(output / "snapshot.json", snapshot)
            for name in ("manifest", "summary"):
                if snapshot.get(name) is not None:
                    write_json(output / f"{name}.json", snapshot[name])
            if snapshot.get("report") is not None:
                (output / "report.md").write_text(snapshot["report"])
            (output / "status.md").write_text(render(snapshot))
            write_json(
                output / "connection.json", dict(status="connected", time=snapshot["retrieved_at"])
            )
            if (
                snapshot["pipeline"]["status"]
                in (
                    "complete",
                    "failed",
                    "no_learning_signal",
                    "cancelled_by_user",
                    "needs_difficulty_revision",
                )
                or args.once
            ):
                return
        except (subprocess.SubprocessError, OSError, ValueError, KeyError) as error:
            write_json(
                output / "connection.json",
                dict(
                    status="unreachable",
                    time=datetime.now(timezone.utc).isoformat(),
                    error=str(error),
                ),
            )
            if args.once:
                raise
        time.sleep(30)


if __name__ == "__main__":
    main()
