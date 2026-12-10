"""Frozen base/selected-RL development and untouched-test comparisons on Jetson."""

import argparse
import fcntl
from pathlib import Path
import time

from ..core import load_config, read_json, write_json
from ..frozen_base import verify as verify_base
from ..repair.train import file_hash
from .long_run import LongRun, hashes, compare_rows, verify_preflight


def main():
    parser = argparse.ArgumentParser()
    for name in ("config", "preflight", "handoff", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--adapter")
    args = parser.parse_args()
    cfg = load_config(args.config)
    handoff = read_json(args.handoff)
    if cfg["cuda_arch"] != "8.7":
        raise ValueError("Final policy comparisons must execute on Jetson")
    verify_preflight(cfg, args.preflight)
    _, _, base_digest = verify_base(cfg)
    if base_digest != handoff["base_files_digest"] or hashes() != handoff["code_hashes"]:
        raise ValueError("Final runtime source/quantized base differs from frozen handoff")
    expected = handoff["selected"]["weights_sha256"]
    if bool(expected) != bool(args.adapter):
        raise ValueError("Selected adapter presence changed")
    if args.adapter and file_hash(Path(args.adapter) / "adapter_model.safetensors") != expected:
        raise ValueError("Selected adapter weights changed during transfer")
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    for name, collect in (
        ("config.json", True),
        ("training-config.json", True),
        ("evaluation-config.json", False),
    ):
        write_json(out / name, {**cfg, "collect_logprobs": collect})
    manifest = dict(
        version="jetson-long-final-v1",
        config=cfg,
        code_hashes=hashes(),
        handoff_sha256=file_hash(args.handoff),
        selected_weights_sha256=expected,
        handoff=handoff,
    )
    write_json(out / "manifest.json", manifest)
    runner = LongRun(out, cfg, manifest)
    runner.deadline = time.monotonic() + 4 * 3600
    runner.status(
        training_rollouts=handoff["training_rollouts"],
        accepted_updates=handoff["accepted_updates"],
        selected_rollouts=handoff["selected"]["rollouts"],
        phase="initializing_final_evaluation",
    )
    results = {}
    plan = handoff["evaluation"]
    from .resident import TrainPool

    with Path(cfg["gpu_lock_path"]).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            with TrainPool(cfg) as pool:
                for label, adapter in (("base", None), ("selected_rl", args.adapter)):
                    if adapter:
                        pool.restore(adapter)
                    else:
                        pool.reset(cfg["learning_rate"])
                    for split in ("development", "test"):
                        if split == "test":
                            runner.status(heldout_opened=True)
                        results[(label, split)] = runner.evaluate(
                            pool,
                            label + "-" + split,
                            plan[split],
                            plan[split + "_repeats"],
                            plan[split + "_generation_seed"],
                            plan[split + "_input_seed"],
                        )
            comparisons = {
                split: compare_rows(results[("base", split)], results[("selected_rl", split)])
                for split in ("development", "test")
            }
            write_json(out / "comparisons.json", comparisons)
            runner.status(status="final_complete", phase="finished")
            write_json(
                out / "summary.json",
                dict(
                    status="final_complete",
                    comparisons=comparisons,
                    selected_rollouts=handoff["selected"]["rollouts"],
                    training_rollouts=handoff["training_rollouts"],
                    accepted_updates=handoff["accepted_updates"],
                    evaluation_device="Jetson Orin",
                    test_used_for_selection=False,
                    elapsed_seconds=time.monotonic() - runner.started,
                ),
            )
        except BaseException as error:
            runner.status(status="failed", error=f"{type(error).__name__}: {error}")
            raise


if __name__ == "__main__":
    main()
