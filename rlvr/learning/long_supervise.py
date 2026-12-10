"""Durable per-device supervisor; prerequisites arrive via the local dispatcher."""

import argparse
import datetime
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from ..core import ROOT, load_config, read_json, write_json


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--device", choices=("t4", "jetson"), required=True)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    load_config(root / "config.json")
    state = root / "supervisor-state.json"
    completed = []
    guard = (root / "supervisor.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def status(**fields):
        write_json(state, dict(device=args.device, updated=now(), completed=completed, **fields))

    def wait_for(name):
        status(status="waiting", phase=name)
        while not (root / name).exists():
            time.sleep(15)
        return read_json(root / name)

    def run(name, module, arguments, timeout):
        command = [sys.executable, "-u", "-m", module, *arguments]
        with (root / (name + ".log")).open("xb") as log:
            child = subprocess.Popen(
                command,
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            status(status="running", phase=name, pid=child.pid, command=command, started=now())
            try:
                code = child.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                child.send_signal(signal.SIGINT)
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                raise
            if code:
                raise RuntimeError(f"{name} exited {code}; inspect {name}.log")
        completed.append(name)

    try:
        run(
            "conformance",
            "rlvr.learning.conformance",
            ["--config", str(root / "config.json"), "--output", str(root / "conformance")],
            1800,
        )
        if args.device == "t4":
            wait_for("READY.json")
        run(
            "preflight",
            "rlvr.learning.resident_smoke",
            [
                "--configured",
                "--config",
                str(root / "config.json"),
                "--output",
                str(root / "preflight"),
            ],
            1800,
        )
        if args.device == "t4":
            run(
                "training",
                "rlvr.learning.long_run",
                [
                    "--config",
                    str(root / "config.json"),
                    "--preflight",
                    str(root / "preflight/result.json"),
                    "--t4-conformance",
                    str(root / "conformance/result.json"),
                    "--jetson-conformance",
                    str(root / "jetson-conformance.json"),
                    "--output",
                    str(root / "experiment"),
                ],
                174000,
            )
            final = read_json(root / "experiment/summary.json")
            status(status="training_complete", phase="awaiting_jetson_final", summary=final)
        else:
            ready = wait_for("FINAL_READY.json")
            arguments = [
                "--config",
                str(root / "config.json"),
                "--preflight",
                str(root / "preflight/result.json"),
                "--handoff",
                str(root / "handoff.json"),
                "--output",
                str(root / "final"),
            ]
            if ready["adapter"]:
                arguments += ["--adapter", str(root / "selected-adapter")]
            run("final", "rlvr.learning.long_final", arguments, 15000)
            status(
                status="final_complete",
                phase="finished",
                summary=read_json(root / "final/summary.json"),
            )
    except BaseException as error:
        previous = read_json(state) if state.exists() else {}
        write_json(
            state,
            {
                **previous,
                "status": "failed",
                "updated": now(),
                "error": f"{type(error).__name__}: {error}",
            },
        )
        raise


if __name__ == "__main__":
    main()
