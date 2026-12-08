"""Independent paired trials; uncertainty is across trials, not timer samples."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from bench_common.statistics import interval
from bench_common.reporting import write_report

from .cases import INPUT_VERSION
from .isolation import ISOLATION_VERSION
from .policy import POLICY_VERSION
from .reward import MIN_CASE_SPEEDUP, MIN_FAMILY_SPEEDUP, MIN_SPEEDUP, TIMER, performance_gate
from .reference import REFERENCE_VERSION

STUDY_VERSION = "paired-trials-log-t-v1"
def summarize(trials):
    from .results import validate_report
    if len(trials) < 3 or len({r["seed"] for r in trials}) != len(trials):
        raise ValueError("repeatability requires at least three distinct seeds")
    identity = ("hardware", "protocol", "source_sha256", "isolation", "submission_policy", "suite")
    for i, report in enumerate(trials):
        validate_report(report)
        if any(report.get(k) != trials[0].get(k) for k in identity):
            raise ValueError("trial source, hardware, or protocol changed")
        if (report["status"] != "passed" or report["profile"] != "full" or report["workload"] != "all"
                or report["kind"] != "agent" or report["device"] != "cuda"
                or report.get("isolation") != ISOLATION_VERSION
                or report.get("submission_policy") != {"version": POLICY_VERSION, "status": "passed"}
                or report["protocol"].get("correctness_deck") != INPUT_VERSION
                or report["protocol"].get("timer") != TIMER
                or report["protocol"]["warmup"] < 10 or report["protocol"]["repeats"] < 30
                or not report.get("performance_gate")):
            raise ValueError("every trial must complete the current full paired protocol")
        if report.get("pair_order") != ("candidate-first" if i % 2 == 0 else "baseline-first"):
            raise ValueError("trial order must alternate candidate-first and baseline-first")
    gates = [performance_gate(r["cases"], r["performance_gate"]["baseline_cases"]) for r in trials]
    baseline_hashes = {r["performance_gate"].get("baseline_source_sha256") for r in trials}
    if (len(baseline_hashes) != 1 or None in baseline_hashes
            or any(r["performance_gate"].get("baseline_version") != REFERENCE_VERSION for r in trials)):
        raise ValueError("paired baseline source or version changed")
    metrics = {"dense": interval([g["dense_geomean_speedup"] for g in gates], MIN_SPEEDUP)}
    for family in ("sampler",):
        metrics[family] = interval([g["family_speedups"][family] for g in gates], MIN_FAMILY_SPEEDUP)
    for case in gates[0]["case_speedups"]:
        metrics[case] = interval([g["case_speedups"][case] for g in gates], MIN_CASE_SPEEDUP)
    statuses = {m["status"] for m in metrics.values()}
    return {"status": "failed" if "failed" in statuses else "inconclusive" if "inconclusive" in statuses else "passed",
            "trial_count": len(trials), "metrics": metrics,
            "method": "pointwise 95% Student-t intervals on independent trial log speedups; approximate normality assumed; not simultaneous intervals",
            "single_run_passes": sum(g["passed"] for g in gates)}


def run_study(args):
    output = Path(args.output).resolve()
    if output.exists():
        raise ValueError("choose a new study output; previous trials are never overwritten")
    if args.trials < 3:
        raise ValueError("at least three trials required (five recommended)")
    output.parent.mkdir(parents=True, exist_ok=True)
    trials_dir = output.with_name(output.stem + "-trials")
    trials_dir.mkdir()  # refuse to reuse a partially completed or selected trial set
    planned = [{"seed": args.seed + i * 1000003,
                "pair_order": "candidate-first" if i % 2 == 0 else "baseline-first"} for i in range(args.trials)]
    study = {"version": STUDY_VERSION, "status": "running", "planned": planned, "trials": [], "artifacts": [],
             "source_sha256": hashlib.sha256(Path(args.implementation).read_bytes()).hexdigest(), "summary": None}
    write_report(output, study)  # commit plan before seeing any outcome
    for i, trial in enumerate(planned):
        path = trials_dir / f"trial-{i + 1}.json"
        log = trials_dir / f"trial-{i + 1}.log"
        command = [sys.executable, "-m", "deepselect_bench.cli", "run", args.implementation,
                   "--require-performance", "--seed", str(trial["seed"]), "--output", str(path),
                   "--name", args.name or Path(args.implementation).stem, "--timeout", str(args.timeout)]
        if i % 2:
            command.append("--baseline-first")
        with log.open("w") as handle:
            proc = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT)
        # Nonzero can mean correct but slower than the point threshold. Retain it.
        if path.exists():
            study["trials"].append(json.loads(path.read_text()))
        study["artifacts"].append({"report": str(path.relative_to(output.parent)), "log": str(log.relative_to(output.parent)),
                                   "exit_code": proc.returncode,
                                   "report_sha256": hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None})
        write_report(output, study)
        print(f"trial {i + 1}/{args.trials}: exit {proc.returncode}", flush=True)
    try:
        if len(study["trials"]) != len(planned):
            raise ValueError("one or more planned trials failed to produce a report")
        study["summary"] = summarize(study["trials"])
        study["status"] = study["summary"]["status"]
    except (ValueError, KeyError, TypeError) as exc:
        study["status"] = "failed"
        study["error"] = str(exc)
    write_report(output, study)
    return study
