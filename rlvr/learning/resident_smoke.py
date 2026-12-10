"""GPU preflight of cold/resident parity, real gradients, reset and saved reload."""

import argparse
import fcntl
from pathlib import Path
import subprocess
import sys

from ..core import ROOT, load_config, read_json, write_json
from ..repair.train import file_hash
from .short_patch import prompt, reference_action
from .tasks import instances


def parity(a, b):
    if a["prompt_ids"] != b["prompt_ids"] or a["completion_ids"] != b["completion_ids"]:
        return False, None
    if len(a["old_logps"]) != len(a["completion_ids"]) or len(b["old_logps"]) != len(
        b["completion_ids"]
    ):
        return False, None
    error = max(abs(x - y) for x, y in zip(a["old_logps"], b["old_logps"]))
    return error <= 0.001, error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--curriculum", action="store_true")
    parser.add_argument("--configured", action="store_true")
    args = parser.parse_args()
    from functools import partial

    if args.curriculum or not args.configured:
        raise ValueError("The released study uses --configured with a prepared duration config")
    configure = lambda cfg: cfg
    program_instances, program_reference = instances, reference_action
    program_prompt = partial(prompt, allow_evaluation=True)
    cfg = configure(load_config(args.config))
    spec = program_instances("train")[0 if args.curriculum else 3]
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.json", cfg)
    request = dict(
        messages=program_prompt(spec), seed=2616121000 if args.curriculum else 2516120900
    )
    write_json(out / "request.json", request)
    sources = [
        "rlvr/model.py",
        "rlvr/precision.py",
        "rlvr/worker.py",
        "rlvr/core.py",
        "rlvr/mini_rollout.py",
        "rlvr/repair/provenance.py",
        "rlvr/learning/resident.py",
        "rlvr/learning/runtime.py",
        "rlvr/learning/short_patch.py",
    ]
    sources += ["rlvr/learning/tasks.py", "rlvr/learning/metrics.py"]
    sources += ["rlvr/frozen_base.py", "rlvr/sdpa_compat.py"]
    result = dict(
        kind="resident_training_runtime_preflight",
        configuration=cfg,
        source_files={name: file_hash(ROOT / name) for name in sources},
        heldout_used=False,
    )

    def state(phase):
        write_json(out / "state.json", dict(status="running", phase=phase))

    def cold(name, adapter=None):
        command = [
            sys.executable,
            "-u",
            "-m",
            "rlvr.worker",
            "turn",
            "--config",
            str(out / "config.json"),
            "--request",
            str(out / "request.json"),
            "--output",
            str(out / f"{name}.json"),
        ]
        if adapter:
            command += ["--adapter", str(adapter)]
        subprocess.run(command, cwd=ROOT, check=True, timeout=300)
        return read_json(out / f"{name}.json")

    with Path(cfg["gpu_lock_path"]).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            state("cold_baseline")
            baseline = cold("cold")
            from .resident import TrainPool

            state("resident_baseline")
            with TrainPool(cfg) as pool:
                warm = pool.rpc("generate", request=request, collect=True)
                write_json(out / "resident.json", warm)
                result["cold_resident_parity"], result["cold_resident_max_error"] = parity(
                    baseline, warm
                )
                if not result["cold_resident_parity"]:
                    raise ValueError("Cold/resident sampling mismatch")
                target = pool.rpc(
                    "teacher", messages=request["messages"], text=program_reference(spec)["text"]
                )
                state("supervised_step")
                learned = pool.learn([target], method="sft", epochs=1, output=str(out / "adapter"))
                write_json(out / "update.json", learned)
                result["supervised_direction"] = (
                    learned["metadata"]["history"][-1]["target_mean_logprob_gain"] > 0
                )
                updated = pool.rpc("generate", request=request, collect=True)
                write_json(out / "updated-resident.json", updated)
                state("reset")
                pool.reset(cfg["learning_rate"])
                restored = pool.rpc("generate", request=request, collect=True)
                write_json(out / "reset.json", restored)
                result["reset_parity"], result["reset_max_error"] = parity(baseline, restored)
                state("resident_checkpoint_restore")
                pool.restore(out / "adapter")
                resident_reload = pool.rpc("generate", request=request, collect=True)
                write_json(out / "resident-reload.json", resident_reload)
                result["resident_restore_parity"], result["resident_restore_max_error"] = parity(
                    updated, resident_reload
                )
                if args.configured:
                    state("on_policy_numerical_update")
                    pool.reset(cfg["learning_rate"])
                    turns = []
                    for i in range(8):
                        turn = pool.rpc(
                            "generate", request={**request, "seed": 2816121000 + i}, collect=True
                        )
                        turns.append(turn)
                        unique = sorted({tuple(x["completion_ids"]) for x in turns})
                        if len(turns) >= 3 and len(unique) > 1:
                            break
                    if len(unique) < 2:
                        raise ValueError("Numerical rollout control needs two distinct responses")
                    rewards = [
                        unique.index(tuple(x["completion_ids"])) / (len(unique) - 1) for x in turns
                    ]
                    write_json(
                        out / "numerical-rl-turns.json",
                        dict(
                            kind="synthetic_reward_numerical_control_not_training_data",
                            turns=turns,
                            rewards=rewards,
                        ),
                    )
                    checked = pool.learn_guarded(
                        turns, rewards=rewards, output=str(out / "numerical-rl")
                    )
                    write_json(out / "numerical-rl-update.json", checked)
                    result["on_policy_rl_direction"] = (
                        checked["updates"] > 0
                        and checked["metadata"]["history"][-1]["advantage_weighted_logprob_change"]
                        > 0
                    )
                    result["on_policy_replay_error"] = checked.get("metadata", {}).get(
                        "max_logprob_difference"
                    )
                    pool.reset(cfg["learning_rate"])
                    after_rl = pool.rpc("generate", request=request, collect=True)
                    result["post_rl_reset_parity"], result["post_rl_reset_max_error"] = parity(
                        baseline, after_rl
                    )
            state("checkpoint_reload")
            reloaded = cold("reloaded", out / "adapter")
            result["checkpoint_reload_parity"], result["reload_max_error"] = parity(
                updated, reloaded
            )
            if not all(
                result[k]
                for k in (
                    "reset_parity",
                    "checkpoint_reload_parity",
                    "resident_restore_parity",
                    "supervised_direction",
                )
            ):
                raise ValueError("Resident reset, supervised update or checkpoint reload failed")
            if args.configured and not (
                result["on_policy_rl_direction"] and result["post_rl_reset_parity"]
            ):
                raise ValueError("Guarded on-policy numerical control failed")
            write_json(out / "result.json", result)
            write_json(out / "state.json", dict(status="passed", phase="finished"))
        except BaseException as error:
            write_json(out / "partial-result.json", result)
            write_json(
                out / "state.json", dict(status="failed", error=f"{type(error).__name__}: {error}")
            )
            raise


if __name__ == "__main__":
    main()
