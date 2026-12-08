"""One actual mini-swe-agent repair episode; local QLoRA policy and protected CUDA repair contract."""

import argparse
import importlib.metadata
from pathlib import Path

from ..core import load_config, read_json
from ..mini_rollout import episode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--adapter")
    args = parser.parse_args()
    config = load_config(args.config)
    if importlib.metadata.version("mini-swe-agent") != config["mini_swe_agent_version"]:
        raise ValueError("mini-swe-agent version mismatch")
    spec = read_json(args.spec)
    if config["reward_mode"] != "cuda-repair-v1" or spec["task"] not in config["tasks"]:
        raise ValueError("Repair instance/config mismatch")
    if config.get("environment_suite"):
        from .environments import validate_spec

        validate_spec(spec)
    if config.get("calibration_only") and spec["split"] != "calibration":
        raise ValueError("Calibration cannot query training or held-out programs")
    if spec.get("language_version", "scalar-v1") != config.get("language_version", "scalar-v1"):
        raise ValueError("Kernel language differs from policy configuration")
    episode(
        config,
        Path(args.config).resolve(),
        spec["task"],
        args.adapter,
        Path(args.output).resolve(),
        args.seed,
        repair_spec=spec,
    )


if __name__ == "__main__":
    main()
