"""Run protected full-task verifiers with an explicit optional Jetson transport port."""

import argparse
import re
import secrets
import shutil
import shlex
import subprocess
import tempfile
import uuid
from pathlib import Path

from .core import ROOT, TASKS, read_json, validate_report, write_json


class InfrastructureError(RuntimeError):
    """Never turn broken grading infrastructure into a negative training reward."""


def image(task, profile):
    return "rlvr-grader:jetson" if profile == "jetson" else f"rlvr-{task}:original"


def docker(args, **kwargs):
    result = subprocess.run(["docker", *args], text=True, capture_output=True, **kwargs)
    if result.returncode:
        raise InfrastructureError(result.stderr[-4000:] or result.stdout[-4000:])
    return result.stdout


def build(profile):
    docker(["info"], timeout=30)
    if profile == "jetson":
        subprocess.run(
            [
                "docker",
                "build",
                "-f",
                str(ROOT / "rlvr/Dockerfile.jetson"),
                "-t",
                "rlvr-grader:jetson",
                str(ROOT / "rlvr"),
            ],
            check=True,
        )
        return
    for task in TASKS:
        subprocess.run(
            [
                "docker",
                "build",
                "-t",
                image(task, profile),
                str(ROOT / "tasks" / task / "environment"),
            ],
            check=True,
        )


def run_container(
    task,
    submission,
    output,
    seed,
    timeout,
    reference=False,
    profile="original",
    reward_mode="binary-v1",
):
    output = Path(output).resolve()
    if output.exists():
        raise InfrastructureError(f"Refusing to reuse report: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    name = "rlvr-verifier-" + uuid.uuid4().hex
    with tempfile.TemporaryDirectory(prefix="rlvr-grade-") as temp:
        logs = Path(temp)
        logs.chmod(0o700)
        tests = ROOT / "tasks" / task / "tests"
        if profile == "jetson":
            from .jetson_transport import stage_tests

            tests = stage_tests(tests, logs / "tests", task)
        if reward_mode == "graded-v1" and not reference:
            from .graded_transport import stage_graded

            if profile != "jetson":
                shutil.copytree(tests, logs / "tests")
                tests = logs / "tests"
            stage_graded(tests, task)
        command = [
            "docker",
            "run",
            "--rm",
            "--name",
            name,
            "--init",
            "--network",
            "none",
            "--shm-size",
            "1g",
            "--cpus",
            "4",
            "--security-opt",
            "no-new-privileges",
            "--cap-drop",
            "NET_RAW",
            "-e",
            "PYTHONPATH=/tests",
            "-e",
            "PYTHONUNBUFFERED=1",
            "-v",
            f"{tests}:/tests:ro",
            "-v",
            f"{logs}:/logs/verifier",
        ]
        command += (
            [
                "--runtime",
                "nvidia",
                "-e",
                "NVIDIA_VISIBLE_DEVICES=all",
                "-e",
                "NVIDIA_DRIVER_CAPABILITIES=compute,utility",
            ]
            if profile == "jetson"
            else ["--gpus", "all"]
        )
        if not reference:
            command += ["-v", f"{Path(submission).resolve()}:/app/submission.py:ro"]
        if reward_mode == "graded-v1" and not reference:
            command += [
                image(task, profile),
                "python3",
                "-m",
                "bench_common.graded_worker",
                "--task",
                task,
                "--implementation",
                "/app/submission.py",
                "--seed",
                str(seed),
                "--output",
                "/logs/verifier/result.json",
                "--transport",
                "host-mapped" if profile == "jetson" else "cuda-ipc",
            ]
        else:
            command += [
                image(task, profile),
                "python3",
                "-m",
                f"{TASKS[task][1]}.cli",
                "run",
                "reference" if reference else "/app/submission.py",
                "--seed",
                str(seed),
                "--output",
                "/logs/verifier/result.json",
                "--timeout",
                str(timeout - 30),
            ]
            command += (
                ["--warmup", "1", "--repeats", "1"] if reference else ["--require-performance"]
            )
        try:
            with output.with_suffix(".log").open("w") as log:
                result = subprocess.run(
                    command, stdout=log, stderr=subprocess.STDOUT, timeout=timeout
                )
            report_path = logs / "result.json"
            if (
                report_path.exists()
                and read_json(report_path).get("status") == "infrastructure_error"
            ):
                report = read_json(report_path)
                write_json(output.with_suffix(".infrastructure.json"), report)
                raise InfrastructureError(f"Protected grading failed: {report.get('error')}")
            if result.returncode not in (0, 1) or not report_path.exists():
                raise InfrastructureError(
                    f"Grader exited {result.returncode} without a valid report; "
                    f"see {output.with_suffix('.log')}"
                )
            report = read_json(report_path)
            if reference:
                write_json(output, report)  # Preserve failed trusted-baseline diagnostics too.
                if report.get("status") != "passed":
                    raise InfrastructureError(
                        f"Trusted baseline preflight failed: {report.get('error')}"
                    )
                expected = 196 if task == "deepselect-topk" else 1156
                if report.get("profile") != "full" or report.get("correctness") != {
                    "passed": expected,
                    "total": expected,
                }:
                    raise InfrastructureError(
                        "Trusted baseline did not cover the complete correctness deck"
                    )
            else:
                error = str(report.get("error") or "").lower()
                failures = (
                    "out of memory",
                    "no kernel image",
                    "driver version is insufficient",
                    "requires linux root",
                    "no insecure fallback",
                    "no module named 'flashinfer'",
                    "no module named 'cv2'",
                    "requires libseccomp",
                    "cannot establish",
                )
                if any(message in error for message in failures):
                    raise InfrastructureError(f"Grading infrastructure failed: {error}")
                validate_report(
                    report, Path(submission).read_bytes().decode("utf-8"), task, reward_mode
                )
            write_json(output, report)
            return report
        except subprocess.TimeoutExpired as exc:
            raise InfrastructureError(
                "Grader timeout: no report accepted; inspect the preserved log"
            ) from exc
        finally:
            # Also stops the container if the Python process is interrupted or times out.
            subprocess.run(
                ["docker", "rm", "-f", name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=30,
            )


def remote(config, arguments, submission=None, output=None):
    host, repo = config["grader_host"], config["grader_repo"]
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.@-]*", host):
        raise ValueError("grader_host must be an SSH alias or user@hostname")
    prefix = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=2",
        host,
    ]
    if submission is None:
        command = f"cd {shlex.quote(repo)} && " + shlex.join(
            ["python3", "-m", "rlvr.verifier", *arguments]
        )
        subprocess.run([*prefix, command], check=True)
        return
    directory = subprocess.check_output(
        [*prefix, "mktemp -d /tmp/rlvr-remote-XXXXXXXX"], text=True
    ).strip()
    if not re.fullmatch(r"/tmp/rlvr-remote-[A-Za-z0-9]+", directory):
        raise InfrastructureError("Invalid remote staging directory")
    try:
        subprocess.run(
            ["scp", "-q", str(submission), f"{host}:{directory}/submission.py"], check=True
        )
        command = f"cd {shlex.quote(repo)} && " + shlex.join(
            [
                "python3",
                "-m",
                "rlvr.verifier",
                *arguments,
                "--submission",
                directory + "/submission.py",
                "--output",
                directory + "/result.json",
            ]
        )
        result = subprocess.run([*prefix, command])
        # Copy diagnostic logs even when grading fails.
        subprocess.run(
            ["scp", "-q", f"{host}:{directory}/result.log", str(Path(output).with_suffix(".log"))],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if result.returncode:
            raise InfrastructureError("Remote verifier failed; inspect its log")
        subprocess.run(["scp", "-q", f"{host}:{directory}/result.json", str(output)], check=True)
    finally:
        subprocess.run([*prefix, shlex.join(["rm", "-rf", "--", directory])], check=True)


def preflight(config):
    if config.get("grader_host"):
        return remote(config, ["preflight", "--profile", config.get("grader_profile", "original")])
    docker(["info"], timeout=30)
    profile = config.get("grader_profile", "original")
    directory = ROOT / "artifacts" / ("preflight-" + uuid.uuid4().hex)
    directory.mkdir(parents=True)
    for task in config["tasks"]:
        docker(["image", "inspect", image(task, profile)], timeout=30)
        # Preserve diagnostics on failures; exercise UID isolation, tensor transport and JIT.
        run_container(
            task,
            None,
            directory / f"{task}.json",
            secrets.randbelow(2**31),
            config["grader_timeout_seconds"],
            reference=True,
            profile=profile,
        )
        print(f"Protected {task} baseline: passed", flush=True)
    return str(directory)


def grade(config, task, submission, output, seed):
    if config.get("grader_host"):
        remote(
            config,
            [
                "grade",
                "--task",
                task,
                "--seed",
                str(seed),
                "--timeout",
                str(config["grader_timeout_seconds"]),
                "--profile",
                config.get("grader_profile", "original"),
                "--reward-mode",
                config.get("reward_mode", "binary-v1"),
            ],
            submission,
            output,
        )
        report = read_json(output)
        validate_report(
            report,
            Path(submission).read_bytes().decode("utf-8"),
            task,
            config.get("reward_mode", "binary-v1"),
        )
        return report
    return run_container(
        task,
        submission,
        output,
        seed,
        config["grader_timeout_seconds"],
        profile=config.get("grader_profile", "original"),
        reward_mode=config.get("reward_mode", "binary-v1"),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["build", "preflight", "grade"])
    parser.add_argument("--profile", choices=["original", "jetson"], default="jetson")
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--reward-mode", choices=["binary-v1", "graded-v1"], default="binary-v1")
    parser.add_argument("--submission")
    parser.add_argument("--output")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=int, default=1900)
    args = parser.parse_args()
    if args.command == "build":
        build(args.profile)
    elif args.command == "preflight":
        preflight(
            {
                "tasks": list(TASKS),
                "grader_timeout_seconds": args.timeout,
                "grader_profile": args.profile,
            }
        )
    else:
        run_container(
            args.task,
            args.submission,
            args.output,
            args.seed,
            args.timeout,
            profile=args.profile,
            reward_mode=args.reward_mode,
        )


if __name__ == "__main__":
    main()
