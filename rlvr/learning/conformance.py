"""Cross-device verifier fixtures, using training programs only."""

import argparse
import fcntl
from pathlib import Path

from ..core import load_config, write_json
from ..repair.benchmark import BEGIN, END, body, source, validate_report, digest
from ..repair.grade import grade
from ..repair.train import file_hash
from .tasks import instances


def fixtures():
    rows = []
    for variant in (3, 6):
        spec = instances("train")[variant]
        starter = source(spec)
        before, rest = starter.split(BEGIN)
        code, after = rest.split(END)
        buggy, fixed = (
            body(spec).splitlines(keepends=True),
            body(spec, True).splitlines(keepends=True),
        )
        candidates = [("starter", starter), ("correct", source(spec, True))]
        for i, (a, b) in enumerate(zip(buggy, fixed)):
            if a != b:
                changed = list(buggy)
                changed[i] = b
                candidates.append(
                    (f"partial-line-{i + 1}", before + BEGIN + "".join(changed) + END + after)
                )
        candidates += [
            ("compile-error", before + BEGIN + "float broken = ;\n" + code + END + after),
            ("policy-error", starter.replace("#define CHECK", "#define CHANGED")),
        ]
        for label, candidate in candidates:
            for repeat in range(2):
                rows.append(
                    dict(
                        id=f"program-{variant}-{label}-{repeat}",
                        instance=spec,
                        kind=label,
                        candidate=candidate,
                        seed=2826121000 + variant * 1009 + repeat,
                    )
                )
    return rows


def projection(records):
    return [
        {
            k: row[k]
            for k in (
                "id",
                "instance",
                "seed",
                "source_sha256",
                "case_deck_sha256",
                "policy_valid",
                "compiled",
                "reward",
                "family_scores",
                "case_passes",
            )
        }
        for row in records
    ]


def compare(a, b):
    expected = fixtures()
    if (
        not a.get("passed")
        or not b.get("passed")
        or {a["cuda_arch"], b["cuda_arch"]} != {"7.5", "8.7"}
    ):
        raise ValueError("Require completed conformance runs from both devices")
    for report in (a, b):
        if len(report["records"]) != len(expected):
            raise ValueError("Incomplete conformance fixture coverage")
        for row, item in zip(report["records"], expected):
            if (
                row["id"] != item["id"]
                or row["instance"] != item["instance"]
                or row["seed"] != item["seed"]
                or row["source_sha256"] != digest(item["candidate"])
                or len(row["case_passes"]) != 24
            ):
                raise ValueError("Conformance fixture identity differs")
    if projection(a["records"]) != projection(b["records"]):
        raise ValueError("Cross-device verifier inputs, policies, or outcomes differ")
    return dict(
        passed=True,
        fixtures=len(a["records"]),
        devices=[a["cuda_arch"], b["cuda_arch"]],
        training_programs_only=True,
    )


def run(config_path, output):
    cfg = load_config(config_path)
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    with Path(cfg["gpu_lock_path"]).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for item in fixtures():
            report = grade(
                cfg, item["candidate"], item["instance"], item["seed"], out / (item["id"] + ".json")
            )
            reward = validate_report(report, item["candidate"], item["instance"], item["seed"])
            if item["kind"] == "correct" and reward != 1:
                raise ValueError("Correct reference failed")
            if item["kind"] == "starter" and reward == 1:
                raise ValueError("Starter control missed a bug")
            if item["kind"] == "policy-error" and report["policy_valid"]:
                raise ValueError("Policy control was accepted")
            if item["kind"] == "compile-error" and (
                not report["policy_valid"] or report.get("compiled")
            ):
                raise ValueError("Compiler failure was not separated from policy validity")
            rows.append(
                dict(
                    id=item["id"],
                    instance=item["instance"],
                    seed=item["seed"],
                    source_sha256=report["source_sha256"],
                    case_deck_sha256=report["case_deck_sha256"],
                    policy_valid=report["policy_valid"],
                    compiled=report.get("compiled"),
                    reward=reward,
                    family_scores=report["family_scores"],
                    case_passes=[x["passed"] for x in report["cases"]],
                )
            )
            write_json(
                out / "state.json",
                dict(status="running", completed=len(rows), planned=len(fixtures())),
            )
    result = dict(
        passed=True, config_sha256=file_hash(config_path), cuda_arch=cfg["cuda_arch"], records=rows
    )
    write_json(out / "result.json", result)
    write_json(out / "state.json", dict(status="passed", completed=len(rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run(args.config, args.output)
