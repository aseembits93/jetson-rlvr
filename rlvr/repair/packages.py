"""Export the three self-contained Harbor tasks, or check their checked-in copies."""

import argparse
from pathlib import Path
import shutil
import tempfile

from ..core import ROOT
from .benchmark import prepare_workspace, source
from .difficulty import TASKS
from .environments import instances
from .harbor import stage


BASE_IMAGE = (
    "nvcr.io/nvidia/l4t-jetpack:r36.4.0@sha256:"
    "34ccf0f3b63c6da9eee45f2e79de9bf7fdf3beda9abfd72bbf285ae9d40bb673"
)
SMOKE_SEED = 20261208
VARIANT = 5  # Two faults, (0, 1), in a training example; never a final holdout.


def export_task(target, task):
    spec = instances("train", (task,))[VARIANT]
    target = stage(target, spec, BASE_IMAGE)
    environment = target / "environment"
    workspace = environment / "app"
    workspace.mkdir()
    prepare_workspace(workspace, spec)
    (environment / "Dockerfile").write_text(
        f"FROM {BASE_IMAGE}\n"
        "RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y "
        "--no-install-recommends python3 build-essential "
        "&& rm -rf /var/lib/apt/lists/*\n"
        "ENV CUDA_HOME=/usr/local/cuda\n"
        "ENV PATH=/usr/local/cuda/bin:${PATH}\n"
        "ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH}\n"
        "ENV PYTHONUNBUFFERED=1\n"
        "WORKDIR /app\nCOPY app/ /app/\n"
    )
    # Harbor supplies the build context and image name. NVIDIA's runtime is used
    # instead of a discrete-GPU device request, which is unsuitable for Jetson.
    (environment / "docker-compose.yaml").write_text(
        "services:\n  main:\n    runtime: nvidia\n    network_mode: none\n"
        "    cap_drop: [NET_RAW]\n"
        '    security_opt: ["no-new-privileges:true"]\n'
        "    environment:\n      NVIDIA_VISIBLE_DEVICES: all\n"
        "      NVIDIA_DRIVER_CAPABILITIES: compute,utility\n"
    )
    config = (target / "task.toml").read_text()
    config = config.replace(f'docker_image = "{BASE_IMAGE}"\n', "")
    config = config.replace("[environment]\n", "[environment]\nbuild_timeout_sec = 1800.0\n")
    config += f'\n[verifier.env]\nRLVR_EVALUATION_SEED = "{SMOKE_SEED}"\n'
    (target / "task.toml").write_text(config)
    solution = target / "solution"
    solution.mkdir()
    (solution / "submission.cu").write_text(source(spec, True))
    (solution / "solve.sh").write_text(
        "#!/bin/bash\nset -euo pipefail\ncp /solution/submission.cu /app/submission.cu\n"
    )
    (solution / "solve.sh").chmod(0o755)
    shutil.copyfile(ROOT / "LICENSE", target / "LICENSE")
    licenses = target / "licenses"
    licenses.mkdir()
    shutil.copyfile(
        ROOT / "licenses/Operator-reference-MIT.txt", licenses / "Operator-reference-MIT.txt"
    )
    (target / "README.md").write_text(
        f"# {task}\n\n"
        "A self-contained Harbor task for ARM64 Jetson Orin, CUDA 12.6, SM87.\n"
        "The Docker build installs the starter and public checks under `/app`.\n"
        "Only the final `submission.cu` is graded in a separate verifier container.\n\n"
        f"This is training example {VARIANT}, with faults 0 and 1. It is a public\n"
        "smoke/development example, not an unopened evaluation program. The full\n"
        "RL protocol uses separately generated, frozen program splits.\n\n"
        f"The default verifier seed is {SMOKE_SEED}; Harbor can override\n"
        "`RLVR_EVALUATION_SEED`. Reward is graded correctness across 24 checks\n"
        "in three equally weighted families. Infrastructure errors leave reward absent.\n\n"
        "`solution/solve.sh` is an oracle control; normal agents do not receive it.\n"
        "`tests/` contains its own verifier code and has no dependency on the host\n"
        "repository. Build context is restricted to `environment/`.\n\n"
        "From the repository root on Jetson:\n\n```bash\n"
        f"PYTHONPATH=. ~/harbor-venv/bin/harbor run --path tasks/{task} --agent oracle \\\n"
        "  --env rlvr.harbor_environment:JetsonDockerEnvironment \\\n"
        f"  --n-concurrent 1 --job-name {task}-oracle\n```\n\n"
        "Use a fresh job name on subsequent runs. The repository's environment\n"
        "adapter enforces static network isolation on Jetson; on a compatible\n"
        "Docker host the task otherwise follows Harbor's standard package layout.\n"
    )
    return target


def package_files(root):
    root = Path(root)
    return {
        str(path.relative_to(root)): (path.read_bytes(), bool(path.stat().st_mode & 0o111))
        for path in root.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    }


def check(output):
    output = Path(output)
    actual = {p.name for p in output.iterdir() if p.is_dir() and (p / "task.toml").exists()}
    if actual != set(TASKS):
        raise ValueError(f"Expected exactly the three published tasks, found {sorted(actual)}")
    with tempfile.TemporaryDirectory() as temporary:
        for task in TASKS:
            expected = export_task(Path(temporary) / task, task)
            if package_files(expected) != package_files(output / task):
                raise ValueError(f"Published package differs from its generator: {task}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "tasks")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check(args.output)
        print("All three published Harbor packages match their generators.")
        return
    if any((args.output / task).exists() for task in TASKS):
        parser.error("Use a fresh output directory; existing task packages are preserved")
    for task in TASKS:
        print(export_task(args.output / task, task))


if __name__ == "__main__":
    main()
