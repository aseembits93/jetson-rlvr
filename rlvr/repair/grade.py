"""Run the SAME protected verifier for RL rewards and Harbor reward files."""

from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import uuid

from ..core import ROOT, write_json
from .benchmark import validate_report


def stage_tests(path, spec):
    path = Path(path)
    package = path / "rlvr" / "repair"
    package.mkdir(parents=True)
    (package.parent / "__init__.py").write_text("")
    for name in (
        "__init__.py",
        "benchmark.py",
        "difficulty.py",
        "argmax.py",
        "prefix_max.py",
        "masked_cumsum.py",
        "environments.py",
        "verifier.py",
    ):
        shutil.copyfile(ROOT / "rlvr/repair" / name, package / name)
    if spec.get("suite") == "cuda-learning-v1":
        learning = package.parent / "learning"
        learning.mkdir()
        (learning / "__init__.py").write_text("")
        shutil.copyfile(ROOT / "rlvr/learning/tasks.py", learning / "tasks.py")
    write_json(path / "instance.json", spec)
    (path / "test.sh").write_text(
        '#!/bin/bash\nset -euo pipefail\nexport PYTHONPATH=/tests\nexport PYTHONDONTWRITEBYTECODE=1\nexec python3 -m rlvr.repair.verifier --seed "${RLVR_EVALUATION_SEED:?}"\n'
    )
    (path / "test.sh").chmod(0o755)


def grade(config, source, spec, seed, output):
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="repair-grade-") as temporary:
        root = Path(temporary)
        tests = root / "tests"
        stage_tests(tests, spec)
        artifact = root / "submission.cu"
        artifact.write_text(source)
        logs = output.with_suffix(".logs")
        logs.mkdir(exist_ok=False)
        name = "rlvr-repair-" + uuid.uuid4().hex[:12]
        command = [
            "docker",
            "run",
            "--name",
            name,
            "--rm",
            "--init",
            "--network",
            "none",
            "--runtime",
            "nvidia",
            "-e",
            "RLVR_CUDA_ARCH=sm_" + config.get("cuda_arch", "8.7").replace(".", ""),
            "-e",
            "NVIDIA_VISIBLE_DEVICES=all",
            "-e",
            "NVIDIA_DRIVER_CAPABILITIES=compute,utility",
            "--security-opt",
            "no-new-privileges",
            "--cap-drop",
            "ALL",
            "--cap-add",
            "SETUID",
            "--cap-add",
            "SETGID",
            "--cap-add",
            "CHOWN",
            "--cap-add",
            "FOWNER",
            "--cap-add",
            "DAC_OVERRIDE",
            "--cap-add",
            "KILL",
            "--pids-limit",
            "128",
            "--memory",
            "3g",
            "--memory-swap",
            "3g",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,exec,nosuid,size=512m",
            "-v",
            f"{tests}:/tests:rw",
            "-v",
            f"{artifact}:/app/submission.cu:ro",
            "-v",
            f"{logs}:/logs/verifier:rw",
            "-e",
            "PYTHONPATH=/tests",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            config["agent_image"],
            "python3",
            "-m",
            "rlvr.repair.verifier",
            "--seed",
            str(seed),
        ]
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=540)
            if result.returncode:
                raise RuntimeError(
                    f"Repair verifier infrastructure failure: {result.stdout[-2000:]} {result.stderr[-3000:]}"
                )
            # Docker root owns protected logs; export copies through a root-only
            # reader container instead of making live oracle files world-readable.
            reader = subprocess.run(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--network",
                    "none",
                    "--cap-drop",
                    "ALL",
                    "--cap-add",
                    "DAC_OVERRIDE",
                    "-v",
                    f"{logs}:/logs:ro",
                    "--entrypoint",
                    "/bin/cat",
                    config["agent_image"],
                    "/logs/result.json",
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            )
            import json

            report = json.loads(reader.stdout)
            validate_report(report, source, spec, seed)
            write_json(output, report)
            return report
        finally:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=30)
            # Directory metadata only, after the candidate container is gone.
            subprocess.run(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--network",
                    "none",
                    "-v",
                    f"{logs}:/logs",
                    config["agent_image"],
                    "chmod",
                    "-R",
                    "a+rX",
                    "/logs",
                ],
                capture_output=True,
                timeout=30,
                check=True,
            )
            subprocess.run(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--network",
                    "none",
                    "-v",
                    f"{tests}:/tests",
                    config["agent_image"],
                    "chown",
                    "-R",
                    f"{os.getuid()}:{os.getgid()}",
                    "/tests",
                ],
                capture_output=True,
                timeout=30,
                check=True,
            )
