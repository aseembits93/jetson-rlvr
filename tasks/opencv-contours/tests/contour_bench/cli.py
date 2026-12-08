import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

from bench_common.cli import positive


def main():
    parser = argparse.ArgumentParser(description="Exact GPU OpenCV RETR_EXTERNAL / CHAIN_APPROX_NONE benchmark")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("implementation", help="reference or a standalone Python CUDA submission")
    run.add_argument("--output", required=True)
    run.add_argument("--name")
    run.add_argument("--seed", type=int, default=20261201)
    run.add_argument("--warmup", type=positive, default=10)
    run.add_argument("--repeats", type=positive, default=30)
    run.add_argument("--timeout", type=positive, default=1800)
    for flag in ("smoke", "check-only", "require-performance", "baseline-first"):
        run.add_argument("--" + flag, action="store_true")
    study = commands.add_parser("study")
    study.add_argument("implementation")
    study.add_argument("--output", required=True)
    study.add_argument("--trials", type=positive, default=5)
    study.add_argument("--seed", type=int, default=20261201)
    study.add_argument("--timeout", type=positive, default=1800)
    profile = commands.add_parser("profile")
    profile.add_argument("implementation")
    profile.add_argument("--output", required=True)
    profile.add_argument("--nsys", default="nsys")
    profile.add_argument("--seed", type=int, default=20261201)
    profile.add_argument("--warmup", type=positive, default=2)
    profile.add_argument("--repeats", type=positive, default=5)
    commands.add_parser("cases")
    args = parser.parse_args()
    if args.command == "cases":
        from .cases import DIAGNOSTIC_CASES, performance_cases

        print(
            json.dumps(
                dict(
                    scored=[c.to_dict() for c in performance_cases()],
                    diagnostic=[c.to_dict() for c in DIAGNOSTIC_CASES],
                ),
                indent=2,
            )
        )
        return
    if args.implementation != "reference" and not Path(args.implementation).is_file():
        parser.error("submission file does not exist")
    if args.command in ("study", "profile"):
        if args.implementation == "reference":
            parser.error(
                "study/profile requires a GPU submission; OpenCV is the paired CPU baseline"
            )
        if args.command == "study":
            from .study import run_study as action
        else:
            from .profiling import collect_profile as action
        result = action(args)
        print(args.command, result["status"], args.output)
        raise SystemExit(0 if result["status"] == "passed" else 1)
    command = [
        sys.executable,
        "-m",
        "contour_bench.worker",
        "--implementation",
        args.implementation,
        "--output",
        args.output,
        "--seed",
        str(args.seed),
        "--warmup",
        str(args.warmup),
        "--repeats",
        str(args.repeats),
    ]
    if args.name:
        command += ["--name", args.name]
    for flag in ("smoke", "check_only", "require_performance", "baseline_first"):
        if getattr(args, flag):
            command.append("--" + flag.replace("_", "-"))
    Path(args.output).unlink(missing_ok=True)
    process = subprocess.Popen(command, start_new_session=True)
    try:
        raise SystemExit(process.wait(timeout=args.timeout))
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        Path(args.output).unlink(missing_ok=True)
        parser.exit(1, "Timeout: no report accepted.\n")


if __name__ == "__main__":
    main()
