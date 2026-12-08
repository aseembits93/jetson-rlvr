"""Frozen, resumable base-versus-RL comparison using actual Harbor trials."""

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import subprocess

from .core import ROOT, TASKS, load_config, read_json, validate_report, write_json
from .evaluation_stats import summarize
from .family_rewards import score


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def code_hashes():
    roots = [ROOT / "rlvr", *[ROOT / "tasks" / task for task in TASKS]]
    return {
        str(path.relative_to(ROOT)): file_hash(path)
        for root in roots
        for path in sorted(root.rglob("*"))
        if path.is_file()
        and path.suffix in (".py", ".json", ".sh", ".md", ".toml", ".cu", ".cpp")
        and "__pycache__" not in path.parts
    }


def initialize(args):
    run = Path(args.training_run).resolve()
    state = read_json(run / "state.json")
    if state.get("status") not in ("completed_budget", "no_reward_variance"):
        raise ValueError("Finish the declared training run before freezing its checkpoint")
    if not state.get("adapter") or state.get("updates", 0) < 1:
        raise ValueError(
            "No real RL checkpoint; cannot compare the base with a synthetic or absent adapter"
        )
    adapter = Path(state["adapter"]).resolve()
    metadata = read_json(adapter / "metadata.json")
    group = read_json(adapter.parent / "rollouts.json")
    rewards = [sample["reward"] for sample in group["samples"]]
    if (
        metadata.get("kind")
        or metadata.get("rewards") != rewards
        or len(set(rewards)) < 2
        or metadata.get("gradient_norm", 0) <= 0
        or metadata.get("reward_mode") != "graded-v1"
    ):
        raise ValueError("Checkpoint lacks a verified-reward optimizer update")
    for sample in group["samples"]:
        if sample["source"] is not None:
            verified = validate_report(
                read_json(sample["verifier_report"]), sample["source"], group["task"], "graded-v1"
            )
            if verified != sample["reward"]:
                raise ValueError("Training reward provenance mismatch")
        elif sample["reward"] != 0:
            raise ValueError("Invalid training artifact has positive reward")
    config = load_config(run / "config.json")
    package = Path(args.tasks).resolve()
    package_manifest = read_json(package / "package-manifest.json")
    image = package_manifest["image"]
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        raise ValueError("Stage the comparison tasks with an immutable Docker image ID")
    training_image = subprocess.check_output(
        [
            "docker",
            "image",
            "inspect",
            config.get("agent_image", "rlvr-grader:jetson"),
            "--format",
            "{{.Id}}",
        ],
        text=True,
    ).strip()
    if training_image != image:
        raise ValueError("Training and comparison tool-container images differ")
    config = {**config, "agent_image": image, "expected_base_identity": metadata["base_identity"]}
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "policy-config.json", config)
    base_cache = Path(metadata["base_cache"])
    base_files = {
        str(path): file_hash(path) for path in sorted(base_cache.iterdir()) if path.is_file()
    }
    manifest = dict(
        version="paired-harbor-family-v1",
        metric="family-balanced-v1",
        harbor_version=importlib.metadata.version("harbor"),
        training_run=str(run),
        training_state=state,
        adapter=str(adapter),
        adapter_sha256=file_hash(adapter / "adapter_model.safetensors"),
        adapter_metadata=metadata,
        base_cache_files=base_files,
        config=config,
        code_hashes=code_hashes(),
        tasks_path=str(package),
        package_manifest=package_manifest,
        final_pairs=20,
        pilot_pairs=4,
        max_attempts=2,
        entries=[],
    )
    for phase, pairs, gen_offset, input_offset in [
        ("pilot", 4, 0, 0),
        ("final", 20, 10000000, 300000000),
    ]:
        for pair in range(pairs):
            for task_index, task in enumerate(TASKS):
                order = ("base", "rl") if (pair + task_index) % 2 == 0 else ("rl", "base")
                for policy in order:
                    manifest["entries"].append(
                        dict(
                            phase=phase,
                            pair=pair,
                            task=task,
                            policy=policy,
                            generation_seed=400000000
                            + gen_offset
                            + task_index * 1000000
                            + pair * 1009,
                            input_seed=800000000
                            + input_offset
                            + task_index * 100000000
                            + pair * 200000,
                        )
                    )
    write_json(output / "manifest.json", manifest)
    return output


def check_frozen(output, manifest):
    if importlib.metadata.version("harbor") != manifest["harbor_version"]:
        raise ValueError("Harbor version differs from the frozen evaluation runtime")
    if manifest["code_hashes"] != code_hashes():
        raise ValueError("Runtime/task files changed after the evaluation manifest was frozen")
    if (
        file_hash(Path(manifest["adapter"]) / "adapter_model.safetensors")
        != manifest["adapter_sha256"]
    ):
        raise ValueError("Frozen RL adapter changed")
    if read_json(output / "policy-config.json") != manifest["config"]:
        raise ValueError("Evaluation policy config changed")
    for name, expected in manifest["package_manifest"]["files"].items():
        if file_hash(Path(manifest["tasks_path"]) / name) != expected:
            raise ValueError(f"Frozen Harbor task file changed: {name}")


async def run_trial(output, manifest, entry, name):
    from harbor.models.trial.config import TrialConfig
    from harbor.trial.trial import Trial

    config = TrialConfig.model_validate(
        dict(
            task={"path": str(Path(manifest["tasks_path"]) / entry["task"])},
            trial_name=name,
            trials_dir=output / "trials",
            agent=dict(
                import_path="rlvr.harbor_agent:MiniQLoRAAgent",
                model_name=manifest["config"]["model"],
                skip_model_parsing=True,
                kwargs=dict(
                    training_config=str(output / "policy-config.json"),
                    task_id=entry["task"],
                    generation_seed=entry["generation_seed"],
                    adapter=manifest["adapter"] if entry["policy"] == "rl" else None,
                ),
            ),
            environment={"import_path": "rlvr.harbor_environment:JetsonDockerEnvironment"},
            verifier={"env": {"RLVR_EVALUATION_SEED": str(entry["input_seed"])}},
        )
    )
    instance = await Trial.create(config)
    result = await instance.run()
    directory = output / "trials" / name
    write_json(directory / "collected-result.json", result.model_dump(mode="json"))
    return collect_trial(output, manifest, entry, name)


def collect_trial(output, manifest, entry, name):
    directory = output / "trials" / name
    result = read_json(directory / "collected-result.json")
    if result.get("exception_info") is not None:
        raise RuntimeError(f"Harbor trial error: {result['exception_info']}")
    report = read_json(directory / "verifier" / "result.json")
    measured = score(report, entry["task"])
    if (result.get("verifier_result") or {}).get("rewards") != {"reward": measured["score"]}:
        raise ValueError("Harbor result does not match the protected family score")
    if report["source_sha256"] != file_hash(directory / "agent" / "final-submission.py"):
        raise ValueError("Protected report does not match this episode final artifact")
    if report["seed"] != entry["input_seed"]:
        raise ValueError("Grader used the wrong paired input seed")
    policy = read_json(directory / "agent" / "policy.json")
    if policy["generation_seed"] != entry["generation_seed"]:
        raise ValueError("Agent used the wrong paired generation seed")
    expected_adapter = manifest["adapter"] if entry["policy"] == "rl" else None
    if policy["adapter"] != expected_adapter:
        raise ValueError("Agent used the wrong policy checkpoint")
    if policy["system_prompt_version"] != manifest["config"].get("system_prompt_version", "v1"):
        raise ValueError("Agent used the wrong system prompt")
    gate = report.get("performance_gate")
    speed = (
        gate.get("dense_geomean_speedup", gate.get("geomean_speedup"))
        if gate
        and measured["policy_eligible"]
        and measured["C_raw"] == 1
        and report["timing_complete"]
        else None
    )
    return {
        **entry,
        **measured,
        "artifact_valid": policy["artifact_valid"],
        "speed_geomean": speed,
        "trial": name,
    }


def render(summary):
    primary = summary["primary"]
    lines = [
        "# Base versus RL: Jetson Harbor evaluation",
        "",
        f"Model: **{summary['model']}**, revision `{summary['revision']}`. "
        f"The RL checkpoint completed {summary['training_updates']} optimizer updates.",
        "",
        f"Metric: family-balanced-v1 (0–1). Outcome: **{primary['conclusion']}**. "
        "20 paired episodes per task; pilot episodes are excluded.",
        "",
        "| Task | Base | RL | RL − base | 95% paired interval |",
        "|---|---:|---:|---:|---|",
    ]
    fmt = lambda values: "unresolved" if values is None else f"[{values[0]:.4f}, {values[1]:.4f}]"
    lines.append(
        f"| Equal-task mean | {primary['base']:.4f} | {primary['rl']:.4f} | {primary['difference']:+.4f} | {fmt(primary['difference_ci95'])} |"
    )
    for task, result in primary["tasks"].items():
        lines.append(
            f"| {task} | {result['base']['mean_score']:.4f} | {result['rl']['mean_score']:.4f} | {result['difference']:+.4f} | {fmt(result['difference_ci95'])} |"
        )
    lines += [
        "",
        "Per-family correctness below is conditional on assessed episodes; coverage is shown. All planned episodes contribute to the primary score.",
        "",
        "| Task / family | Base correctness | RL correctness | Assessed episodes (base/RL) |",
        "|---|---:|---:|---|",
    ]
    for task, result in primary["tasks"].items():
        for family in result["base"]["families"]:
            base, tuned = (result[policy]["families"][family] for policy in ("base", "rl"))
            val = lambda x: "unassessed" if x is None else f"{x:.2%}"
            lines.append(
                f"| {task} / {family} | {val(base['mean_correctness'])} | {val(tuned['mean_correctness'])} | {base['measured_episodes']}/{tuned['measured_episodes']} |"
            )
    lines += [
        "",
        "| Task / policy | Valid artifact | Policy eligible | Fully correct | Original success (95% Wilson interval) | Timed correct episodes |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for task, result in primary["tasks"].items():
        for policy in ("base", "rl"):
            row = result[policy]
            lines.append(
                f"| {task} / {policy} | {row['valid_artifact_rate']:.1%} | {row['policy_eligible_rate']:.1%} | {row['full_correctness_rate']:.1%} | {row['binary_success_rate']:.1%} {fmt(row['binary_success_ci95'])} | {row['timed_correct_episodes']} |"
            )
    lines += [
        "",
        "Exact budgets, speed diagnostics, coverage and all paired differences are in `summary.json`; model, task, runtime and seed provenance are frozen in `manifest.json`.",
        "",
        "Scope: these two training tasks, with fresh generation/input seeds, on the Jetson grader port. This does not establish generalization to new tasks.",
        "",
    ]
    return "\n".join(lines)


async def evaluate(output):
    output = Path(output).resolve()
    manifest = read_json(output / "manifest.json")
    check_frozen(output, manifest)
    for path, expected in manifest["base_cache_files"].items():
        if file_hash(path) != expected:
            raise ValueError("Frozen quantized base cache changed")
    rows = []
    for index, entry in enumerate(manifest["entries"]):
        record = output / "episodes" / f"{index:03d}.json"
        if record.exists():
            stored = read_json(record)
            validated = collect_trial(output, manifest, entry, stored["trial"])
            if stored != validated:
                raise ValueError("Saved episode score differs from its protected evidence")
            rows.append(validated)
            continue
        check_frozen(output, manifest)
        for attempt in range(manifest["max_attempts"]):
            name = f"{entry['phase']}-{index:03d}-{entry['task']}-{entry['policy']}-a{attempt}"
            path = output / "trials" / name
            if path.exists():
                continue  # Preserve interrupted attempt and consume its retry slot.
            write_json(
                output / "state.json",
                dict(status="running", entry=index, trial=name, completed=len(rows)),
            )
            try:
                row = await run_trial(output, manifest, entry, name)
            except Exception as error:
                write_json(
                    output / "failures" / f"{index:03d}-a{attempt}.json",
                    dict(entry=entry, error=f"{type(error).__name__}: {error}"),
                )
                print(f"Unresolved attempt {name}: {error}", flush=True)
                continue
            write_json(record, row)
            rows.append(row)
            print(
                f"{len(rows)}/{len(manifest['entries'])}: {name} score={row['score']:.6f}",
                flush=True,
            )
            break
        else:
            write_json(
                output / "state.json", dict(status="unresolved", entry=index, completed=len(rows))
            )
            raise RuntimeError("Evaluation incomplete: fixed infrastructure retry limit reached")
    primary = summarize(
        [row for row in rows if row["phase"] == "final"], list(TASKS), manifest["final_pairs"]
    )
    summary = dict(
        metric="family-balanced-v1",
        manifest_sha256=file_hash(output / "manifest.json"),
        model=manifest["config"]["model"],
        revision=manifest["config"]["revision"],
        adapter_sha256=manifest["adapter_sha256"],
        training_updates=manifest["training_state"]["updates"],
        budgets={
            key: manifest["config"][key]
            for key in (
                "agent_step_limit",
                "max_prompt_tokens",
                "max_new_tokens",
                "temperature",
                "agent_wall_time_seconds",
                "agent_command_timeout_seconds",
            )
        },
        primary=primary,
        pilot_episodes=sum(row["phase"] == "pilot" for row in rows),
        final_episodes=sum(row["phase"] == "final" for row in rows),
    )
    write_json(output / "summary.json", summary)
    (output / "report.md").write_text(render(summary))
    write_json(output / "state.json", dict(status="complete", completed=len(rows)))
    print(json.dumps(primary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["init", "run"])
    parser.add_argument("--training-run")
    parser.add_argument("--tasks")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "init":
        initialize(args)
    else:
        asyncio.run(evaluate(args.output))
