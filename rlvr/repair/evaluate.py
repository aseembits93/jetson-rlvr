"""Frozen base/RL Harbor comparison on held-out programs and generation/input seeds."""

import argparse
import asyncio
import importlib.metadata
from pathlib import Path
from statistics import mean

from ..core import read_json, write_json
from ..evaluation_stats import interval
from .benchmark import TASKS, FAMILIES, validate_report
from .harbor import stage, trial
from .train import check_frozen, file_hash


def summarize(rows, entries):
    key = lambda r: (r["instance"]["id"], r["repeat"], r["policy"])
    index = {key(r): r for r in rows}
    if len(index) != len(rows) or set(index) != {key(e) for e in entries}:
        raise ValueError("Every declared comparison episode must be present exactly once")
    tasks = {}
    deltas = {}
    for task in TASKS:
        program_ids = sorted({r["instance"]["id"] for r in rows if r["instance"]["task"] == task})
        values = {policy: [] for policy in ("base", "rl")}
        for policy in values:
            for program in program_ids:
                values[policy].append(
                    mean(
                        r["reward"]
                        for r in rows
                        if r["instance"]["id"] == program and r["policy"] == policy
                    )
                )
        deltas[task] = [r - b for b, r in zip(values["base"], values["rl"])]
        task_row = {}
        for policy in values:
            selected = [r for r in rows if r["instance"]["task"] == task and r["policy"] == policy]
            task_row[policy] = dict(
                mean_reward=mean(values[policy]),
                episodes=len(selected),
                fully_correct_rate=mean(r["fully_correct"] for r in selected),
                policy_valid_rate=mean(r["policy_valid"] for r in selected),
                family_scores={f: mean(r["family_scores"][f] for r in selected) for f in FAMILIES},
                mean_turns=mean(r["turns"] for r in selected),
            )
        task_row.update(
            difference=mean(deltas[task]),
            difference_ci95=interval({task: deltas[task]}),
            program_pair_differences=deltas[task],
        )
        tasks[task] = task_row
    base = mean(t["base"]["mean_reward"] for t in tasks.values())
    tuned = mean(t["rl"]["mean_reward"] for t in tasks.values())
    ci = interval(deltas)
    return dict(
        base=base,
        rl=tuned,
        difference=tuned - base,
        difference_ci95=ci,
        tasks=tasks,
        conclusion="supported_improvement"
        if ci and ci[0] > 0
        else "supported_regression"
        if ci and ci[1] < 0
        else "inconclusive",
        uncertainty_unit="program variant (all three paired repeats resampled together), stratified by task",
        bootstrap_resamples=10000,
        analysis_seed=73021,
    )


def collect(directory, entry, adapter):
    directory = Path(directory)
    result = read_json(directory / "collected-result.json")
    if result.get("exception_info"):
        raise RuntimeError("Unresolved Harbor trial")
    report = read_json(directory / "verifier/result.json")
    source = (directory / "agent/final-submission.cu").read_text()
    reward = validate_report(report, source, entry["instance"], entry["input_seed"])
    if (result.get("verifier_result") or {}).get("rewards") != {"reward": reward}:
        raise ValueError("Harbor reward disagrees with protected evidence")
    policy = read_json(directory / "agent/policy.json")
    expected = adapter if entry["policy"] == "rl" else None
    if policy["adapter"] != expected or policy["generation_seed"] != entry["generation_seed"]:
        raise ValueError("Wrong policy or seed")
    sample = read_json(directory / "agent/mini-episode/sample.json")
    return dict(
        **entry,
        reward=reward,
        fully_correct=report["fully_correct"],
        policy_valid=report["policy_valid"],
        family_scores=report["family_scores"],
        turns=len(sample["turns"]),
        trial=str(directory),
    )


async def evaluate(training, output):
    training, output = Path(training).resolve(), Path(output).resolve()
    manifest = read_json(training / "manifest.json")
    check_frozen(training, manifest, runtime=False)
    state = read_json(training / "state.json")
    if (
        state["status"] not in ("completed_budget", "no_reward_variance")
        or state["updates"] < 1
        or not state["adapter"]
    ):
        raise ValueError(
            "Need a finished training run with a genuine verified-reward RL checkpoint"
        )
    adapter = Path(state["adapter"])
    metadata = read_json(adapter / "metadata.json")
    group = read_json(adapter.parent / "rollouts.json")
    rewards = []
    input_seed = manifest["training_groups"][group["step"]]["input_seed"]
    for sample in group["samples"]:
        rewards.append(
            validate_report(
                read_json(sample["verifier_report"]),
                sample["source"] or "// invalid artifact\n",
                group["instance"],
                input_seed,
            )
        )
    if (
        metadata.get("kind")
        or metadata["gradient_norm"] <= 0
        or metadata["reward_mode"] != "cuda-repair-v1"
        or metadata["rewards"] != rewards
        or len(set(rewards)) < 2
        or metadata["base_identity"] != manifest["base_identity"]
    ):
        raise ValueError("RL adapter lacks verified update provenance")
    for path, expected in manifest["base_cache_files"].items():
        if file_hash(path) != expected:
            raise ValueError("Quantized base changed")
    frozen = dict(
        protocol_sha256=file_hash(training / "manifest.json"),
        adapter_sha256=file_hash(adapter / "adapter_model.safetensors"),
        adapter=str(adapter),
        training_updates=state["updates"],
        harbor_version=importlib.metadata.version("harbor"),
        entries=manifest["evaluation_entries"],
        metric="cuda-repair-v1",
        config=manifest["config"],
    )
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        if read_json(output / "manifest.json") != frozen:
            raise ValueError("Frozen evaluation identity changed")
    else:
        write_json(output / "manifest.json", frozen)
    packages = output / "tasks"
    for entry in frozen["entries"]:
        spec = entry["instance"]
        target = packages / spec["id"]
        if not target.exists():
            stage(target, spec, manifest["config"]["agent_image"])
    package_hashes = {
        str(p.relative_to(packages)): file_hash(p)
        for p in sorted(packages.rglob("*"))
        if p.is_file()
    }
    if (output / "package-hashes.json").exists():
        if read_json(output / "package-hashes.json") != package_hashes:
            raise ValueError("Harbor package files changed")
    else:
        write_json(output / "package-hashes.json", package_hashes)
    rows = []
    for i, entry in enumerate(frozen["entries"]):
        check_frozen(training, manifest, runtime=False)
        if file_hash(adapter / "adapter_model.safetensors") != frozen["adapter_sha256"]:
            raise ValueError("RL checkpoint changed")
        record = output / "episodes" / f"{i:03d}.json"
        if record.exists():
            stored = read_json(record)
            row = collect(stored["trial"], entry, str(adapter))
            if stored != row:
                raise ValueError("Saved score differs from protected ledger")
            rows.append(row)
            continue
        write_json(
            output / "state.json",
            dict(
                status="running",
                completed=len(rows),
                planned=len(frozen["entries"]),
                active_entry=entry,
            ),
        )
        for attempt in range(manifest["max_infrastructure_attempts"]):
            name = f"heldout-{i:03d}-{entry['policy']}-a{attempt}"
            directory = output / "trials" / name
            if directory.exists():
                continue
            try:
                await trial(
                    packages / entry["instance"]["id"],
                    output / "trials",
                    name,
                    entry["input_seed"],
                    config_path=training / "config.json",
                    generation_seed=entry["generation_seed"],
                    adapter=str(adapter) if entry["policy"] == "rl" else None,
                )
                row = collect(directory, entry, str(adapter))
            except Exception as error:
                write_json(
                    output / "failures" / f"{i:03d}-a{attempt}.json",
                    dict(entry=entry, error=f"{type(error).__name__}: {error}"),
                )
                continue
            write_json(record, row)
            rows.append(row)
            print(
                f"Harbor {len(rows)}/{len(frozen['entries'])}: {name} reward={row['reward']:.6f}",
                flush=True,
            )
            break
        else:
            write_json(
                output / "state.json",
                dict(status="unresolved", completed=len(rows), planned=len(frozen["entries"])),
            )
            raise RuntimeError(
                "Fixed infrastructure retry budget exhausted; no comparison claim is available"
            )
    primary = summarize(rows, frozen["entries"])
    summary = dict(
        primary=primary,
        training_updates=state["updates"],
        episodes=len(rows),
        metric="cuda-repair-v1",
        model=manifest["config"]["model"],
        revision=manifest["config"]["revision"],
    )
    write_json(output / "summary.json", summary)
    ci = primary["difference_ci95"]
    lines = [
        "# Jetson CUDA repair: base versus RL",
        "",
        f"Model: {summary['model']}. Verified RL updates: {state['updates']}.",
        "",
        f"Primary graded score: base **{primary['base']:.4f}**, RL **{primary['rl']:.4f}**, difference **{primary['difference']:+.4f}**.",
        f"95% paired program-cluster bootstrap interval: {ci if ci else 'unresolved'}. Outcome: **{primary['conclusion']}**.",
        "",
        "| Task | Base graded | RL graded | Base fully correct | RL fully correct |",
        "|---|---:|---:|---:|---:|",
    ]
    for task, row in primary["tasks"].items():
        lines.append(
            f"| {task} | {row['base']['mean_reward']:.4f} | {row['rl']['mean_reward']:.4f} | {row['base']['fully_correct_rate']:.1%} | {row['rl']['fully_correct_rate']:.1%} |"
        )
    lines += [
        "",
        "72 episodes: 12 held-out program variants × 3 generation/input seed pairs × 2 policies. Both policies use the same NF4 base, mini-swe-agent action/token/sampling budgets, Docker image, and correctness-only Harbor verifier. All planned attempts contribute; infrastructure failures abort the comparison.",
        "",
        "Scope: a small synthetic CUDA repair suite across three operation families. Held-out programs change loop traversal, but share the operation contracts. This does not establish improvement on the original TopK/contours tasks or arbitrary CUDA programming. No speed claim is made. Pilot episodes are excluded, and the checkpoint rule and evaluation seeds were frozen before RL.",
        "",
    ]
    (output / "report.md").write_text("\n".join(lines))
    write_json(
        output / "state.json",
        dict(status="complete", completed=len(rows), planned=len(frozen["entries"])),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--training", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    asyncio.run(evaluate(args.training, args.output))
