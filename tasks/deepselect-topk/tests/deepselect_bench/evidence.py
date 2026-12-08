"""Validate profiling and repeatability artifacts against a benchmark run."""
import json
import math
import statistics
from pathlib import Path

from .cases import INPUT_VERSION, distribution_cases
from .profiling import PROFILE_DISTRIBUTIONS, PROFILE_VERSION, bandwidth_check, digest, parse_trace
from .repeatability import STUDY_VERSION, summarize


def owned_path(root, relative):
    if not isinstance(relative, str) or not relative:
        raise ValueError("missing evidence file")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("evidence must be inside the evidence directory")
    return path


def validate_evidence(report, binding, evidence_dir):
    """Missing evidence is reported; mismatched supplied evidence is an error."""
    if not all(binding.get(k) for k in ("profile_file", "profile_sha256", "study_file", "study_sha256")):
        return {"status": "missing", "reason": "full GPU profile and independent repeated trials required"}
    root = Path(evidence_dir)
    profile_path = owned_path(root, binding["profile_file"])
    study_path = owned_path(root, binding["study_file"])
    for path, expected in ((profile_path, binding["profile_sha256"]), (study_path, binding["study_sha256"])):
        if digest(path) != expected:
            raise ValueError("evidence digest mismatch")
    profile, study = json.loads(profile_path.read_text()), json.loads(study_path.read_text())
    if (profile.get("version") != PROFILE_VERSION or profile.get("status") != "passed"
            or profile.get("profile") != "full" or profile.get("correctness_deck") != INPUT_VERSION
            or profile.get("repeats", 0) < 3 or profile.get("warmup", 0) < 1
            or profile.get("hardware") != report["hardware"]
            or not report.get("source_sha256") or profile.get("source_sha256") != report["source_sha256"]):
        raise ValueError("profile does not match the current full protocol, source and hardware")
    cases = distribution_cases(distributions=PROFILE_DISTRIBUTIONS)
    flags = []
    for role in ("candidate", "reference"):
        evidence = profile["roles"][role]
        expected_source = report["source_sha256"] if role == "candidate" else report["performance_gate"].get("baseline_source_sha256")
        if evidence.get("source_sha256") != expected_source:
            raise ValueError("profile implementation source changed")
        for suffix in ("trace", "sqlite"):
            path = owned_path(root, str((profile_path.parent / evidence[suffix]).relative_to(root.resolve())))
            if digest(path) != evidence[suffix + "_sha256"]:
                raise ValueError("raw trace digest mismatch")
        labels = [f"dsbench:{i}:{j}" for i in range(len(cases)) for j in range(profile["repeats"])]
        parsed = parse_trace(profile_path.parent / evidence["sqlite"], labels)
        if len(evidence["cases"]) != len(cases):
            raise ValueError("incomplete distribution profile")
        for i, (case, row) in enumerate(zip(cases, evidence["cases"], strict=True)):
            if any(row.get(k) != v for k, v in case.to_dict().items()):
                raise ValueError("profile case differs from versioned deck")
            expected_samples = [parsed[f"dsbench:{i}:{j}"] for j in range(profile["repeats"])]
            median = statistics.median(s["gpu_span_us"] for s in expected_samples)
            if row["samples"] != expected_samples or not math.isclose(row["gpu_median_us"], median, rel_tol=1e-9):
                raise ValueError("profile summary differs from GPU trace")
            nbytes = (case.width if case.ragged else case.batch * case.width) * 4
            if row["bandwidth_check"] != bandwidth_check(nbytes, median, profile["memory_spec"]):
                raise ValueError("hardware-bound summary mismatch")
            if row["bandwidth_check"]["status"] in ("review-required", "unknown-hardware"):
                flags.append(f"{role}:{case.id}:{row['bandwidth_check']['status']}")
    if study.get("version") != STUDY_VERSION or study.get("source_sha256") != report["source_sha256"]:
        raise ValueError("study version or source mismatch")
    planned, trials, artifacts = study["planned"], study["trials"], study["artifacts"]
    if len(planned) != len(trials) or len(artifacts) != len(trials):
        raise ValueError("study omitted planned trials")
    for plan, trial, artifact in zip(planned, trials, artifacts, strict=True):
        if any(trial[k] != plan[k] for k in ("seed", "pair_order")):
            raise ValueError("study deviates from its declared plan")
        path = owned_path(root, str((study_path.parent / artifact["report"]).relative_to(root.resolve())))
        if digest(path) != artifact["report_sha256"] or json.loads(path.read_text()) != trial:
            raise ValueError("study raw trial mismatch")
    if binding["report_sha256"] not in {a["report_sha256"] for a in artifacts}:
        raise ValueError("report must belong to the declared study")
    summary = summarize(trials)
    if study["summary"] != summary or study["status"] != summary["status"]:
        raise ValueError("repeatability summary mismatch")
    return {"status": summary["status"] if not flags else "review-required",
            "repeatability": summary, "profile_case_count": len(cases), "hardware_flags": flags,
            "profile_sha256": binding["profile_sha256"], "study_sha256": binding["study_sha256"]}
