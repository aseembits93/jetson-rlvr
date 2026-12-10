"""Root verifier, unprivileged nvcc/kernel subprocesses, CPU-only private oracle.

The candidate gets its own source and one case's inputs. It cannot read /tests,
the expected answers, supervisor memory, or /logs/verifier. Every case is scored.
Infrastructure errors leave Harbor reward.txt absent.
"""

import argparse
import ctypes
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import tempfile

from .benchmark import (
    VERSION,
    FAMILIES,
    cases,
    digest,
    outputs_match,
    policy,
    read_source,
    validate_report,
)


def write(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def run_unprivileged(command, directory, stdin="", timeout=15):
    uid = 23456

    def demote():
        os.setgroups([])
        os.setgid(uid)
        os.setuid(uid)
        resource.setrlimit(resource.RLIMIT_FSIZE, (64 * 1024 * 1024, 64 * 1024 * 1024))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    env = dict(
        PATH="/usr/local/cuda/bin:/usr/bin:/bin",
        HOME=str(directory),
        TMPDIR=str(directory),
        LD_LIBRARY_PATH="/usr/local/cuda/lib64:/usr/local/nvidia/lib64:/usr/lib/x86_64-linux-gnu:/usr/lib/aarch64-linux-gnu/nvidia",
        CUDA_CACHE_PATH=str(directory / "cuda-cache"),
    )
    # Candidate grammar forbids host calls; still bound and kill descendants.
    with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(
            command,
            cwd=directory,
            env=env,
            stdin=subprocess.PIPE,
            stdout=output,
            stderr=errors,
            preexec_fn=demote,
            start_new_session=True,
        )
        timed_out = False
        try:
            process.communicate(stdin.encode(), timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=10)
        output.seek(0)
        errors.seek(0)
        stdout, stderr = (
            output.read(1024 * 1024).decode(errors="replace"),
            errors.read(10000).decode(errors="replace"),
        )
        if process.returncode in (-9, 137) and not timed_out:
            raise RuntimeError("Unexpected SIGKILL/OOM in verifier subprocess")
        if process.returncode == 80:
            raise RuntimeError("CUDA infrastructure initialization/allocation failed: " + stderr)
        if "cuda:" in stderr.lower() and any(
            term in stderr.lower()
            for term in (
                "out of memory",
                "initialization error",
                "insufficient driver",
                "driver shutting down",
                "system not yet initialized",
                "no kernel image",
                "invalid device function",
                "unknown error",
            )
        ):
            raise RuntimeError("CUDA infrastructure failure: " + stderr)
        return process.returncode, stdout, stderr, timed_out


def grade(candidate, spec, seed, logs):
    if os.geteuid() != 0:
        raise RuntimeError("Protected verifier requires root inside the GPU container")
    if ctypes.CDLL(None).prctl(4, 0, 0, 0, 0):
        raise RuntimeError("Cannot protect supervisor memory")
    deck = cases(spec["task"], seed)
    arch = os.environ.get("RLVR_CUDA_ARCH", "sm_87")
    if arch not in ("sm_87", "sm_75"):
        raise ValueError("Unsupported verifier CUDA architecture")
    eligible, reason = policy(candidate, spec)
    report = dict(
        version=VERSION,
        instance=spec,
        seed=seed,
        source_sha256=digest(candidate),
        policy_valid=eligible,
        policy_error=reason,
        cases=[],
        case_deck_sha256=digest(json.dumps(deck, sort_keys=True)),
        cuda_arch=arch,
    )
    result = None
    with tempfile.TemporaryDirectory(prefix="repair-executor-") as temporary:
        directory = Path(temporary)
        os.chown(directory, 23456, 23456)
        directory.chmod(0o700)
        staged = directory / "submission.cu"
        staged.write_text(candidate)
        staged.chmod(0o444)
        if eligible:
            code, stdout, stderr, timeout = run_unprivileged(
                [
                    "/usr/local/cuda/bin/nvcc",
                    "-O2",
                    "-arch=" + arch,
                    str(staged),
                    "-o",
                    str(directory / "kernel"),
                ],
                directory,
                timeout=90,
            )
            (logs / "compile.log").write_text(stdout + stderr)
            result = code == 0 and not timeout
            report["compiled"] = result
            report["compile_timed_out"] = timeout
            # nvcc missing, shared library failures, host compiler failures are infrastructure.
            if code in (126, 127) or any(
                s in stderr.lower()
                for s in (
                    "no space left",
                    "out of memory",
                    "cannot find compiler",
                    "error while loading shared libraries",
                )
            ):
                raise RuntimeError("CUDA compiler infrastructure failure: " + stderr)
        for case in deck:
            passed, error, assessed = False, reason or "compile_failed", False
            if result:
                code, output, stderr, timeout = run_unprivileged(
                    [str(directory / "kernel")], directory, case["input"]
                )
                assessed = True
                try:
                    actual = list(map(float, output.split()))
                    passed = (
                        code == 0
                        and not timeout
                        and outputs_match(spec["task"], actual, case["expected"])
                    )
                except ValueError:
                    passed = False
                error = (
                    None
                    if passed
                    else (
                        "timeout"
                        if timeout
                        else f"wrong_output_or_kernel_error:{code} " + stderr[:500]
                    )
                )
            report["cases"].append(
                dict(
                    id=case["id"],
                    family=case["family"],
                    passed=passed,
                    assessed=assessed,
                    error=error,
                )
            )
    report["family_scores"] = {
        f: sum(c["passed"] for c in report["cases"] if c["family"] == f) / 8 for f in FAMILIES
    }
    report["reward"] = sum(report["family_scores"].values()) / len(FAMILIES) if eligible else 0.0
    report["fully_correct"] = eligible and all(c["passed"] for c in report["cases"])
    validate_report(report, candidate, spec, seed)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="/tests/instance.json")
    parser.add_argument("--submission", default="/app/submission.cu")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--logs", default="/logs/verifier")
    args = parser.parse_args()
    os.umask(0o077)
    logs = Path(args.logs)
    logs.mkdir(parents=True, exist_ok=True)
    logs.chmod(0o700)
    # Harbor stages tests after the agent finishes, in a separate verifier container.
    Path(args.spec).parent.chmod(0o700)
    if any((logs / name).exists() for name in ("result.json", "reward.txt", "reward.json")):
        raise ValueError("Use a fresh verifier directory")
    try:
        spec = json.loads(Path(args.spec).read_text())
        try:
            candidate = read_source(args.submission)
        except (OSError, ValueError, UnicodeError):
            candidate = "// invalid artifact\n"
        report = grade(candidate, spec, args.seed, logs)
        write(logs / "result.json", report)
        # Publication is last: no reward file is produced on infrastructure errors.
        (logs / "reward.txt.tmp").write_text(f"{report['reward']:.17g}\n")
        (logs / "reward.txt.tmp").replace(logs / "reward.txt")
        print(
            json.dumps({"reward": report["reward"], "fully_correct": report["fully_correct"]}),
            flush=True,
        )
    except BaseException as error:
        write(logs / "infrastructure.json", dict(error=f"{type(error).__name__}: {error}"))
        raise


if __name__ == "__main__":
    main()
