import argparse
import json
import os
import signal
import subprocess
import sys
from pathlib import Path


from bench_common.cli import positive

def main():
    parser = argparse.ArgumentParser(description="DeepSelect Bench · agent-written TopK evaluation")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="evaluate an implementation in a fresh subprocess")
    run.add_argument("implementation", help="reference or path to a Python module defining topk")
    run.add_argument("--name", help="model + agent name; defaults to implementation")
    run.add_argument("--kind", choices=["agent", "baseline"], default="agent")
    run.add_argument("--output", required=True)
    run.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    run.add_argument("--workload", choices=["all", "sampler"], default="all")
    run.add_argument("--seed", type=int, default=20261130)
    run.add_argument("--warmup", type=positive, default=10)
    run.add_argument("--repeats", type=positive, default=30)
    run.add_argument("--timeout", type=positive, default=1800)
    run.add_argument("--smoke", action="store_true")
    run.add_argument("--check-only", action="store_true")
    run.add_argument("--require-performance", action="store_true", help="require the full correctness and speedup reward")
    run.add_argument("--baseline-first", action="store_true", help="reverse the paired timing order")
    profile = commands.add_parser("profile", help="collect separate Nsight GPU traces and distribution panels")
    profile.add_argument("implementation")
    profile.add_argument("--output", required=True, help="new summary JSON; traces are saved alongside it")
    profile.add_argument("--nsys", default="nsys")
    profile.add_argument("--seed", type=int, default=20261130)
    profile.add_argument("--warmup", type=positive, default=2)
    profile.add_argument("--repeats", type=positive, default=5)
    profile.add_argument("--smoke", action="store_true")
    study = commands.add_parser("study", help="repeat full paired trials with distinct seeds and confidence intervals")
    study.add_argument("implementation")
    study.add_argument("--output", required=True)
    study.add_argument("--name")
    study.add_argument("--trials", type=positive, default=5)
    study.add_argument("--seed", type=int, default=20261130)
    study.add_argument("--timeout", type=positive, default=1800, help="per-trial timeout")
    commands.add_parser("cases", help="print the fixed performance deck")
    args = parser.parse_args()
    if args.command == "cases":
        from .cases import PERFORMANCE_CASES
        print(json.dumps([c.to_dict() for c in PERFORMANCE_CASES], indent=2))
    elif args.command in ("profile", "study"):
        try:
            if args.command == "profile":
                from .profiling import collect_profile
                result = collect_profile(args)
            else:
                from .repeatability import run_study
                result = run_study(args)
        except (ValueError, OSError) as exc:
            parser.exit(1, f"Evaluation failed: {exc}\n")
        print(f"{args.command}: {result['status']}; {args.output}")
        raise SystemExit(0 if result["status"] == "passed" else 1)
    else:
        builtin = args.implementation == "reference"
        if not builtin and not Path(args.implementation).is_file():
            parser.error("implementation must be reference or an existing Python file")
        if not builtin and args.kind == "baseline":
            parser.error("baseline is reserved for reference")
        cmd = [sys.executable, "-m", "deepselect_bench.worker", "--implementation", args.implementation,
               "--name", args.name or args.implementation, "--kind", "baseline" if builtin else args.kind,
               "--output", args.output, "--device", args.device, "--workload", args.workload,
               "--seed", str(args.seed), "--warmup", str(args.warmup), "--repeats", str(args.repeats)]
        cmd += [flag for flag, enabled in [("--smoke", args.smoke), ("--check-only", args.check_only),
                                         ("--require-performance", args.require_performance),
                                         ("--baseline-first", args.baseline_first)] if enabled]
        # Delete stale output before launching, so a timeout can never reuse an old pass.
        Path(args.output).unlink(missing_ok=True)
        proc = subprocess.Popen(cmd, start_new_session=True)
        try:
            raise SystemExit(proc.wait(timeout=args.timeout))
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            Path(args.output).unlink(missing_ok=True)
            parser.exit(1, f"Evaluation exceeded {args.timeout}s; no result was accepted.\n")


if __name__ == "__main__":
    main()
