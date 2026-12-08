"""Device diagnostics and memory guard for the CUDA repair experiment."""

import argparse
import json
import platform
import subprocess
from pathlib import Path
from .core import write_json


def check_memory(config):
    if Path("/proc/meminfo").exists():
        fields = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        available = int(fields["MemAvailable"].split()[0]) / 1024**2
        if available < config["min_available_memory_gib"]:
            raise RuntimeError(
                f"Only {available:.2f} GiB available; need "
                f"{config['min_available_memory_gib']} GiB before loading"
            )


def doctor(args):
    import importlib.metadata as metadata
    import torch
    import bitsandbytes as bnb

    result = dict(
        platform=platform.platform(),
        python=platform.python_version(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        bitsandbytes=bnb.__version__,
        cuda_available=torch.cuda.is_available(),
    )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA PyTorch unavailable")
    result["gpu"] = torch.cuda.get_device_name(0)
    result["capability"] = list(torch.cuda.get_device_capability(0))
    layer = bnb.nn.Linear4bit(
        64, 32, quant_type="nf4", compress_statistics=True, compute_dtype=torch.bfloat16
    ).cuda()
    x = torch.randn(2, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    layer(x).sum().backward()
    result["nf4_backward"] = bool(torch.isfinite(x.grad).all() and x.grad.norm() > 0)
    if not result["nf4_backward"]:
        raise RuntimeError("NF4 backward failed")
    docker = subprocess.run(["docker", "info"], text=True, capture_output=True)
    result["docker_access"] = docker.returncode == 0
    result["docker_error"] = docker.stderr[-1000:] if docker.returncode else None
    result["packages"] = {
        p: metadata.version(p) for p in ("transformers", "peft", "accelerate", "numpy")
    }
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["doctor"])
    parser.add_argument("--output")
    doctor(parser.parse_args())


if __name__ == "__main__":
    main()
