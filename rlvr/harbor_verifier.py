"""Protected Harbor entry point: complete-deck grading -> family reward.txt.

Staged in the verifier-only /tests/rlvr package, never in the agent workspace.
Infrastructure failures deliberately leave reward.txt absent.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys

from .family_rewards import score
from .rewards import TOTALS, components


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.chmod(0o644)
    temporary.replace(path)


def publish(report, task, logs):
    """Accept only a validated report; publish the scalar as the final operation."""
    logs = Path(logs)
    if (logs / "reward.txt").exists() or (logs / "reward.json").exists():
        raise ValueError("Refusing to reuse Harbor reward files")
    result = score(report, task)
    result["protected_report_sha256"] = hashlib.sha256(
        (logs / "result.json").read_bytes()
    ).hexdigest()
    write_json(logs / "family-score.json", result)
    reward = logs / "reward.txt"
    temporary = logs / "reward.txt.tmp"
    temporary.write_text(f"{result['score']:.17g}\n")
    temporary.chmod(0o644)
    temporary.replace(reward)
    return result


def invalid_artifact(task, seed, reason):
    # There is no callable UTF-8 source to grade. Preserve the extraction reason;
    # the empty source is explicitly a sentinel, not the candidate's source.
    report = dict(
        task=task,
        seed=seed,
        schema_version=2,
        grading_protocol="full-deck-v1",
        reward_version="graded-v1",
        profile="full",
        source_code="",
        source_sha256=hashlib.sha256(b"").hexdigest(),
        source_is_sentinel=True,
        artifact_valid=False,
        status="failed",
        reward=0,
        error=reason,
        submission_policy=dict(status="not_established"),
        correctness=dict(passed=0, total=TOTALS[task], attempted=0, complete=False),
        correctness_cases=[],
        timing_complete=False,
        performance_gate=None,
    )
    report["reward_components"] = components(report, task)
    report["rlvr_reward"] = report["reward_components"]["R"]
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=TOTALS, required=True)
    parser.add_argument("--submission", default="/app/submission.py")
    parser.add_argument("--logs", default="/logs/verifier")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--transport", choices=["host-mapped", "cuda-ipc"], default="host-mapped")
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    os.umask(0o077)
    logs = Path(args.logs)
    logs.mkdir(parents=True, exist_ok=True)
    logs.chmod(0o700)
    if any((logs / name).exists() for name in ("result.json", "reward.txt", "reward.json")):
        raise ValueError("Use a fresh Harbor verifier directory")
    try:
        try:
            fd = os.open(args.submission, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as file:
                info = os.fstat(file.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_size > 262144:
                    raise ValueError("Submission is not a bounded regular file")
                source = file.read(262145)
            if len(source) > 262144:
                raise ValueError("Submission exceeds 256 KiB")
            source.decode("utf-8")
        except (FileNotFoundError, UnicodeError, ValueError) as error:
            report = invalid_artifact(args.task, args.seed, f"Invalid submission artifact: {error}")
            write_json(logs / "result.json", report)
        else:
            command = [
                sys.executable,
                "-u",
                "-m",
                "bench_common.graded_worker",
                "--task",
                args.task,
                "--implementation",
                args.submission,
                "--seed",
                str(args.seed),
                "--transport",
                args.transport,
                "--output",
                str(logs / "result.json"),
            ]
            with (logs / "grader.log").open("w") as log:
                (logs / "grader.log").chmod(0o644)
                process = subprocess.run(
                    command, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout
                )
            if process.returncode not in (0, 1):
                raise RuntimeError(f"Protected grader exited {process.returncode}; see grader.log")
            report = json.loads((logs / "result.json").read_text())
            if report.get("source_sha256") != hashlib.sha256(source).hexdigest():
                raise ValueError("Protected report does not match the submitted artifact")
        result = publish(report, args.task, logs)
        print(json.dumps(result), flush=True)
    except Exception as error:
        write_json(
            logs / "infrastructure.json",
            dict(status="unresolved", error=f"{type(error).__name__}: {error}"),
        )
        raise


if __name__ == "__main__":
    main()
