"""Create versioned ARM64 Harbor packages with protected family-balanced grading."""

import argparse
import hashlib
import shutil
from pathlib import Path

from .core import ROOT, TASKS, write_json
from .graded_transport import stage_graded
from .jetson_transport import stage_tests


def stage(output, image="rlvr-grader:jetson"):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    for task in TASKS:
        source = ROOT / "tasks" / task
        target = output / task
        target.mkdir()
        shutil.copyfile(source / "instruction.md", target / "instruction.md")
        tests = stage_tests(source / "tests", target / "tests", task)
        stage_graded(tests, task)
        package = tests / "rlvr"
        package.mkdir()
        for name in ("__init__.py", "rewards.py", "family_rewards.py", "harbor_verifier.py"):
            shutil.copyfile(ROOT / "rlvr" / name, package / name)
        (tests / "test.sh").write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            'export PYTHONPATH="/tests"\n'
            ': "${RLVR_EVALUATION_SEED:?Set the frozen evaluation input seed}"\n'
            f"exec python3 -m rlvr.harbor_verifier --task {task} "
            '--seed "$RLVR_EVALUATION_SEED" --transport host-mapped\n'
        )
        (tests / "test.sh").chmod(0o755)
        environment = target / "environment"
        environment.mkdir()
        # Harbor's agent environment only receives the final artifact; mini's
        # actual shell commands run in the existing per-action GPU sandboxes.
        (environment / "docker-compose.yaml").write_text(
            "services:\n  main:\n"
            f'    image: "{image}"\n'
            '    command: ["sleep", "infinity"]\n'
            "    runtime: nvidia\n    working_dir: /app\n"
            "    network_mode: none\n    shm_size: 1gb\n"
            "    cap_drop: [NET_RAW]\n"
            '    security_opt: ["no-new-privileges:true"]\n'
            "    environment:\n      NVIDIA_VISIBLE_DEVICES: all\n"
            "      NVIDIA_DRIVER_CAPABILITIES: compute,utility\n"
        )
        (target / "task.toml").write_text(
            'schema_version = "1.4"\nartifacts = ["/app/submission.py"]\n\n'
            f'[task]\nname = "jetson-family-v1/{task}"\n'
            '[metadata]\nmetric = "family-balanced-v1"\n'
            f'original_task = "{task}"\n'
            # Actual mini actions/queries share a strict 3600-second deadline.
            # Leave time for Python/container startup and final artifact transfer.
            "[agent]\ntimeout_sec = 3900.0\n"
            '[verifier]\ntimeout_sec = 1900.0\nenvironment_mode = "separate"\nuser = "root"\n'
            f'[environment]\ndocker_image = "{image}"\n'
            'cpus = 4\nmemory_mb = 6144\nnetwork_mode = "no-network"\n'
        )
    hashes = {
        str(path.relative_to(output)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(output.rglob("*"))
        if path.is_file()
    }
    write_json(
        output / "package-manifest.json",
        dict(metric="family-balanced-v1", image=image, files=hashes),
    )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--image", default="rlvr-grader:jetson")
    args = parser.parse_args()
    print(stage(args.output, args.image))
