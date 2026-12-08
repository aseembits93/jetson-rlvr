"""Prepare a machine-local run config without changing the checked-in template."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from .core import ROOT, load_config, write_json
from .runtime import harbor_python, require_frozen_image


def prepare(template, output, *, image=None, policy_interpreter=None, harbor_interpreter=None):
    output = Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Preserving existing configuration: {output}")
    config = load_config(template)
    selected_image = image or config.get("agent_image", "rlvr-grader:jetson")
    inspected = subprocess.check_output(
        ["docker", "image", "inspect", selected_image, "--format", "{{.Id}}"], text=True
    ).strip()
    config["agent_image"] = inspected
    require_frozen_image(config)
    interpreter = Path(policy_interpreter or sys.executable).expanduser().absolute()
    if not interpreter.is_file() or not os.access(interpreter, os.X_OK):
        raise ValueError(f"Policy interpreter is not executable: {interpreter}")
    # Preserve the venv's interpreter path; resolving its symlink would select
    # the system Python and silently lose the CUDA packages installed in it.
    config["policy_python"] = str(interpreter)
    config["harbor_python"] = harbor_python(config, harbor_interpreter)
    if config.get("calibration_only") or config.get("environment_suite"):
        lock = Path.home() / ".cache/rlvr/jetson-repair-gpu.lock"
        lock.parent.mkdir(parents=True, exist_ok=True)
        config["gpu_lock_path"] = str(lock)
    write_json(output, config)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", default=str(ROOT / "rlvr/configs/jetson-repair.json"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--image", help="Locally built image tag or immutable image ID")
    parser.add_argument(
        "--policy-python", help="CUDA-enabled Python 3.10; defaults to this interpreter"
    )
    parser.add_argument(
        "--harbor-python", help="Harbor Python 3.12; defaults to ~/harbor-venv/bin/python"
    )
    args = parser.parse_args()
    config = prepare(
        args.template,
        args.output,
        image=args.image,
        policy_interpreter=args.policy_python,
        harbor_interpreter=args.harbor_python,
    )
    print(f"Prepared {Path(args.output).resolve()} with image {config['agent_image']}")


if __name__ == "__main__":
    main()
