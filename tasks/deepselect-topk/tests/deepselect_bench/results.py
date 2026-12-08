"""Validate benchmark reports and their raw timing evidence."""
import hashlib
import math
import statistics

from . import SUITE_VERSION
from .cases import INPUT_VERSION, correctness_cases, performance_cases
from .reward import performance_gate


def validate_report(report):
    if report.get("schema_version") != 1 or report.get("suite") != SUITE_VERSION:
        raise ValueError("unsupported report schema or suite")
    if report.get("status") not in ("passed", "failed"):
        raise ValueError("invalid report status")
    if report.get("kind") not in ("agent", "baseline"):
        raise ValueError("invalid implementation kind")
    if report.get("source_code") is not None and hashlib.sha256(report["source_code"].encode()).hexdigest() != report["source_sha256"]:
        raise ValueError("source artifact does not match its hash")
    if report.get("profile") not in ("full", "smoke") or report.get("workload") not in ("all", "sampler"):
        raise ValueError("invalid deck")
    checks = report["correctness"]
    if report["protocol"].get("correctness_deck") != INPUT_VERSION:
        raise ValueError("unknown correctness deck")
    expected_total = 2 * len(correctness_cases(report["workload"], report["profile"] == "smoke"))
    if report["status"] == "passed" and (checks["total"] != expected_total or checks["passed"] != checks["total"]):
        raise ValueError("passing report has incomplete correctness checks")
    expected = {c.id: c.to_dict() for c in performance_cases(report["workload"], report["profile"] == "smoke")}
    validate_timings(report["cases"], expected, report["protocol"]["repeats"])
    gate = report.get("performance_gate")
    if gate is not None:
        if report["profile"] != "full" or report["workload"] != "all":
            raise ValueError("performance reward requires the full deck")
        validate_timings(gate["baseline_cases"], expected, report["protocol"]["repeats"])
        recomputed = performance_gate(report["cases"], gate["baseline_cases"])
        if any(gate.get(k) != v for k, v in recomputed.items()) or report.get("reward") != int(recomputed["passed"]):
            raise ValueError("performance reward disagrees with measured latencies")
        if "baseline_source_code" in gate and hashlib.sha256(gate["baseline_source_code"].encode()).hexdigest() != gate.get("baseline_source_sha256"):
            raise ValueError("paired baseline source does not match its hash")
    return report


def validate_timings(cases, expected, repeats):
    seen = set()
    for case in cases:
        if case["id"] in seen or case["id"] not in expected:
            raise ValueError("duplicate or unknown performance case")
        seen.add(case["id"])
        if any(case.get(k) != v for k, v in expected[case["id"]].items()):
            raise ValueError("performance case does not match the versioned deck")
        for metric in ("median_us", "min_us", "p95_us", "effective_gbps"):
            value = case[metric]
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"invalid {metric}")
        samples = case["samples_us"]
        if len(samples) != repeats or not samples or any(not math.isfinite(s) or s <= 0 for s in samples):
            raise ValueError("invalid timing samples")
        if not math.isclose(statistics.median(samples), case["median_us"], rel_tol=1e-9):
            raise ValueError("median disagrees with raw samples")
        if case["min_us"] != min(samples) or case["p95_us"] != sorted(samples)[math.ceil(.95 * len(samples)) - 1]:
            raise ValueError("summary disagrees with raw samples")
