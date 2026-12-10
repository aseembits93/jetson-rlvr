"""Evaluate the published adapter on its now-public historical evaluation suite."""

import argparse
from pathlib import Path
import subprocess
import sys

from ..core import ROOT, load_config, read_json, write_json
from ..frozen_base import verify
from ..repair.train import file_hash
from .long_run import hashes, verify_preflight


def prepare(config, preflight, adapter, output):
    cfg = load_config(config)
    verify_preflight(cfg, preflight)
    _, _, base_digest = verify(cfg)
    protocol = read_json(ROOT / "experiments/duration/protocol.json")
    if base_digest != protocol["base_files_digest"]:
        raise ValueError("The released adapter requires the exact archived NF4 base")
    if (
        file_hash(Path(adapter) / "adapter_model.safetensors")
        != protocol["selected_weights_sha256"]
    ):
        raise ValueError("Adapter differs from the published checkpoint")
    if Path(output).exists():
        raise FileExistsError(f"Preserving existing evaluation: {output}")
    handoff = Path(output).with_name(Path(output).name + "-handoff.json")
    if handoff.exists():
        raise FileExistsError(f"Preserving existing handoff: {handoff}")
    write_json(
        handoff,
        dict(
            version="published-duration-checkpoint-reproduction-v1",
            selected=dict(rollouts=2000, weights_sha256=protocol["selected_weights_sha256"]),
            code_hashes=hashes(),
            base_files_digest=base_digest,
            evaluation=protocol["jetson_evaluation"],
            training_rollouts=2000,
            accepted_updates=104,
            test_used_for_selection=False,
            historical_source_commit=protocol["historical_source_commit"],
            reproduction_of_public_results=True,
            new_blind_evaluation=False,
        ),
    )
    return handoff


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "preflight", "adapter", "output"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    handoff = prepare(args.config, args.preflight, args.adapter, args.output)
    subprocess.run(
        [
            sys.executable,
            "-u",
            "-m",
            "rlvr.learning.long_final",
            "--config",
            args.config,
            "--preflight",
            args.preflight,
            "--adapter",
            args.adapter,
            "--handoff",
            str(handoff),
            "--output",
            args.output,
        ],
        cwd=ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
