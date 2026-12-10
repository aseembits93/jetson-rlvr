"""Prepare a local duration-study config with verified weights and image identity."""

import argparse
import importlib.metadata
import os
from pathlib import Path
import subprocess

from ..core import ROOT, load_config, write_json
from ..frozen_base import verify


def prepare(output, device, image, cache=None, gpu_lock=None):
    import torch

    output = Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Preserving existing configuration: {output}")
    expected = (8, 7) if device == "jetson" else (7, 5)
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != expected:
        raise ValueError(f"This configuration requires a {device} GPU ({expected})")
    cfg = load_config(ROOT / "experiments/duration/config-template.json")
    if cache is None:
        if device != "jetson":
            raise ValueError("Copy the pinned Jetson NF4 cache to T4 and supply --base-cache")
        # Construct or reuse the original BF16 NF4 serialization on its origin
        # platform; policy arithmetic is configured separately after loading.
        from ..model import load

        original = load_config(ROOT / "rlvr/configs/jetson-repair.json")
        model, _ = load(original)
        cache = model._rlvr_base_cache
        del model
        import gc

        gc.collect()
        torch.cuda.empty_cache()
    cfg.update(
        grader_profile=device,
        cuda_arch="8.7" if device == "jetson" else "7.5",
        min_available_memory_gib=4.5 if device == "jetson" else 8.0,
        frozen_base_cache=str(Path(cache).expanduser().resolve()),
        expected_runtime_identity=dict(
            model=cfg["model"],
            revision=cfg["revision"],
            torch=torch.__version__,
            bitsandbytes=importlib.metadata.version("bitsandbytes"),
            transformers=importlib.metadata.version("transformers"),
            quantization="nf4-double-bfloat16-v1",
        ),
    )
    if (
        cfg["expected_runtime_identity"]["transformers"] != "4.57.3"
        or importlib.metadata.version("peft") != "0.18.0"
        or importlib.metadata.version("mini-swe-agent") != "2.4.6"
    ):
        raise ValueError("Use the study's pinned runtime dependencies")
    verify(cfg)
    cfg["agent_image"] = subprocess.check_output(
        ["docker", "image", "inspect", image, "--format", "{{.Id}}"], text=True
    ).strip()
    from ..runtime import require_frozen_image

    require_frozen_image(cfg)
    lock = (
        Path(gpu_lock).expanduser()
        if gpu_lock
        else Path.home() / ".cache/rlvr/jetson-repair-gpu.lock"
    )
    lock.parent.mkdir(parents=True, exist_ok=True)
    cfg["gpu_lock_path"] = str(lock.resolve())
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    write_json(output, cfg)
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("jetson", "t4"), required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--base-cache")
    parser.add_argument("--gpu-lock")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    cfg = prepare(args.output, args.device, args.image, args.base_cache, args.gpu_lock)
    print(f"Prepared {Path(args.output).resolve()} using {cfg['frozen_base_cache']}")


if __name__ == "__main__":
    main()
