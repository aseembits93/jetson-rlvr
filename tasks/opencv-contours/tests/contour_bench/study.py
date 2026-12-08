"""Precommitted independent trials, including failures and marginal outcomes."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

from bench_common.isolation import ISOLATION_VERSION
from bench_common.statistics import interval
from bench_common.reporting import write_report
from .policy import POLICY_VERSION
from .results import validate_report
from .reward import MIN_CASE_SPEEDUP, MIN_SPEEDUP

STUDY_VERSION = "contours-external-none-paired-log-t-v3"


def summarize(trials):
    if len(trials) < 3 or len({r["seed"] for r in trials}) != len(trials):
        raise ValueError("at least three independent seeds required")
    identity = ("hardware", "protocol", "source_sha256", "isolation", "submission_policy", "suite")
    for i, r in enumerate(trials):
        validate_report(r)
        if any(r.get(k) != trials[0].get(k) for k in identity):
            raise ValueError("source, hardware, or protocol changed between trials")
        if (
            r["status"] != "passed"
            or r["profile"] != "full"
            or r["kind"] != "agent"
            or not r.get("performance_gate")
            or r["isolation"] != ISOLATION_VERSION
            or r["submission_policy"] != dict(version=POLICY_VERSION, status="passed")
        ):
            raise ValueError("every trial must complete the full protected paired protocol")
        if r["pair_order"] != ("candidate-first" if i % 2 == 0 else "baseline-first"):
            raise ValueError("measurement order must alternate")
    hashes = {r["performance_gate"].get("baseline_source_sha256") for r in trials}
    if len(hashes) != 1 or None in hashes:
        raise ValueError("baseline source changed")
    gates = [r["performance_gate"] for r in trials]
    metrics = {"aggregate": interval([g["geomean_speedup"] for g in gates], MIN_SPEEDUP)}
    for case in gates[0]["case_speedups"]:
        metrics[case] = interval([g["case_speedups"][case] for g in gates], MIN_CASE_SPEEDUP)
    statuses = {m["status"] for m in metrics.values()}
    return dict(
        status="failed"
        if "failed" in statuses
        else "inconclusive"
        if "inconclusive" in statuses
        else "passed",
        trial_count=len(trials),
        metrics=metrics,
        single_run_passes=sum(g["passed"] for g in gates),
        method="Pointwise 95% Student-t intervals on independent trial log speedups; approximate normality assumed; not simultaneous intervals.",
    )


def run_study(args):
    output = Path(args.output).resolve()
    if output.exists() or args.trials < 3:
        raise ValueError("choose a new output and at least three trials (five recommended)")
    output.parent.mkdir(parents=True, exist_ok=True)
    directory = output.with_name(output.stem + "-trials")
    directory.mkdir()
    planned = [
        dict(
            seed=args.seed + i * 1000003,
            pair_order="candidate-first" if i % 2 == 0 else "baseline-first",
        )
        for i in range(args.trials)
    ]
    study = dict(
        version=STUDY_VERSION,
        status="running",
        planned=planned,
        trials=[],
        artifacts=[],
        summary=None,
        source_sha256=hashlib.sha256(Path(args.implementation).read_bytes()).hexdigest(),
    )
    write_report(output, study)
    for i, plan in enumerate(planned):
        path, log = directory / f"trial-{i + 1}.json", directory / f"trial-{i + 1}.log"
        command = [
            sys.executable,
            "-m",
            "contour_bench.cli",
            "run",
            args.implementation,
            "--require-performance",
            "--output",
            str(path),
            "--seed",
            str(plan["seed"]),
            "--timeout",
            str(args.timeout),
        ]
        if i % 2:
            command.append("--baseline-first")
        with log.open("w") as handle:
            proc = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT)
        if path.exists():
            study["trials"].append(json.loads(path.read_text()))
        study["artifacts"].append(
            dict(
                report=str(path.relative_to(output.parent)),
                log=str(log.relative_to(output.parent)),
                exit_code=proc.returncode,
                report_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
                if path.exists()
                else None,
            )
        )
        write_report(output, study)
        print(f"trial {i + 1}/{args.trials}: exit {proc.returncode}", flush=True)
    try:
        if len(study["trials"]) != len(planned):
            raise ValueError("missing planned trial report; no outcome may be discarded")
        if any(r["source_sha256"] != study["source_sha256"] for r in study["trials"]):
            raise ValueError("source changed after committing the plan")
        study["summary"] = summarize(study["trials"])
        study["status"] = study["summary"]["status"]
    except (ValueError, KeyError, TypeError) as exc:
        study.update(status="failed", error=str(exc))
    write_report(output, study)
    return study
