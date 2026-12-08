import hashlib
import math
import statistics

from bench_common.isolation import ISOLATION_VERSION
from .policy import POLICY_VERSION
from . import APPROXIMATION_MODE, INPUT_VERSION, REFERENCE_VERSION, RETRIEVAL_MODE, SUITE_VERSION
from .cases import DIAGNOSTIC_CASES, correctness_cases, performance_cases
from .reward import TIMER, performance_gate


def validate_timings(rows, cases, repeats, complete=True):
    expected = {c.id: c.to_dict() for c in cases}
    if len({r["id"] for r in rows}) != len(rows) or (
        complete and {r["id"] for r in rows} != set(expected)
    ):
        raise ValueError("incomplete or duplicate timing cases")
    for row in rows:
        if row["id"] not in expected or any(
            row.get(k) != v for k, v in expected[row["id"]].items()
        ):
            raise ValueError("case metadata changed")
        samples = row["samples_us"]
        if len(samples) != repeats or any(
            type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in samples
        ):
            raise ValueError("invalid timing samples")
        if (
            statistics.median(samples) != row["median_us"]
            or min(samples) != row["min_us"]
            or sorted(samples)[math.ceil(0.95 * len(samples)) - 1] != row["p95_us"]
        ):
            raise ValueError("summary disagrees with samples")


def validate_report(r):
    if (
        r.get("schema_version") != 1
        or r.get("suite") != SUITE_VERSION
        or r.get("status") not in ("passed", "failed")
    ):
        raise ValueError("unsupported report")
    protocol = r["protocol"]
    if any(type(protocol.get(k)) is not int or protocol[k] < 1 for k in ("warmup", "repeats")):
        raise ValueError("invalid sample counts")
    if (
        protocol.get("reference") != REFERENCE_VERSION
        or protocol.get("correctness_deck") != INPUT_VERSION
        or protocol.get("timer") != TIMER
        or protocol.get("opencv_threads") != 1
        or protocol.get("retrieval_mode") != RETRIEVAL_MODE
        or protocol.get("approximation_mode") != APPROXIMATION_MODE
    ):
        raise ValueError("unknown protocol")
    if r.get("profile") not in ("full", "smoke") or r.get("kind") not in ("agent", "baseline"):
        raise ValueError("invalid profile or kind")
    if hashlib.sha256(r["source_code"].encode()).hexdigest() != r["source_sha256"]:
        raise ValueError("source hash mismatch")
    total = 2 * len(correctness_cases(r["profile"] == "smoke"))
    if r["status"] == "passed" and r["correctness"] != {"passed": total, "total": total}:
        raise ValueError("incomplete correctness")
    if r["isolation"] != ISOLATION_VERSION:
        raise ValueError("unknown isolation protocol")
    if (
        r["kind"] == "agent"
        and r["status"] == "passed"
        and r["submission_policy"] != dict(version=POLICY_VERSION, status="passed")
    ):
        raise ValueError("missing current submission policy")
    if r["status"] != "passed" and r.get("reward") == 1:
        raise ValueError("failed report cannot earn reward")
    validate_timings(
        r["cases"],
        performance_cases(r["profile"] == "smoke"),
        protocol["repeats"],
        complete=bool(r["cases"]),
    )
    validate_timings(
        r["diagnostics"], DIAGNOSTIC_CASES, protocol["repeats"], complete=bool(r["diagnostics"])
    )
    gate = r.get("performance_gate")
    if gate:
        if (
            r["profile"] != "full"
            or r["kind"] != "agent"
            or protocol["warmup"] < 10
            or protocol["repeats"] < 30
        ):
            raise ValueError("reward requires full paired protocol")
        validate_timings(r["diagnostics"], DIAGNOSTIC_CASES, protocol["repeats"])
        validate_timings(gate["baseline_cases"], performance_cases(), protocol["repeats"])
        recomputed = performance_gate(r["cases"], gate["baseline_cases"])
        if any(gate.get(k) != v for k, v in recomputed.items()) or r["reward"] != int(
            recomputed["passed"]
        ):
            raise ValueError("reward disagrees with measured samples")
        baseline_hash = gate.get("baseline_source_sha256", "")
        if (
            gate.get("baseline_version") != REFERENCE_VERSION
            or not isinstance(baseline_hash, str)
            or len(baseline_hash) != 64
            or any(c not in "0123456789abcdef" for c in baseline_hash)
        ):
            raise ValueError("wrong baseline version")
    elif r.get("reward") == 1:
        raise ValueError("reward missing performance gate")
    return r
