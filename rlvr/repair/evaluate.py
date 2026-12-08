"""Frozen base/RL Harbor comparison on held-out programs and generation/input seeds."""

import argparse
import asyncio
import importlib.metadata
from pathlib import Path
from statistics import mean

from ..core import read_json, write_json
from ..evaluation_stats import interval
from .benchmark import FAMILIES, validate_report
from .harbor import stage, trial
from .train import check_frozen, file_hash
from .provenance import verify_episode


def summarize(rows, entries, *, comparison_family_size=None, minimum_graded_gain=0.05):
    key = lambda r: (r["instance"]["id"], r["repeat"], r["policy"])
    index = {key(r): r for r in rows}
    if len(index) != len(rows) or set(index) != {key(e) for e in entries}:
        raise ValueError("Every declared comparison episode must be present exactly once")
    if not entries:
        raise ValueError("Need a nonempty frozen comparison")
    for entry in entries:
        measured = index[key(entry)]
        if measured["instance"] != entry["instance"]:
            raise ValueError("Measured program differs from the frozen comparison")
        for field in ("input_seed", "generation_seed"):
            if field in entry and measured.get(field) != entry[field]:
                raise ValueError("Measured seed differs from the frozen comparison")
    task_names = list(dict.fromkeys(entry["instance"]["task"] for entry in entries))
    family_size = len(task_names) if comparison_family_size is None else comparison_family_size
    if (
        type(family_size) is not int
        or family_size < len(task_names)
        or not 0 <= minimum_graded_gain <= 1
    ):
        raise ValueError("Invalid comparison family or minimum effect")
    simultaneous_confidence = 1 - 0.05 / family_size
    tasks = {}
    deltas = {}
    for task in task_names:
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
                compiled_rate=mean(r["compiled"] for r in selected)
                if all("compiled" in r for r in selected)
                else None,
                mean_generated_tokens=mean(r["generated_tokens"] for r in selected)
                if all("generated_tokens" in r for r in selected)
                else None,
            )
        task_row.update(
            difference=mean(deltas[task]),
            difference_ci95=interval({task: deltas[task]}),
            simultaneous_difference_ci=interval(
                {task: deltas[task]}, confidence=simultaneous_confidence
            ),
            program_pair_differences=deltas[task],
        )
        simultaneous = task_row["simultaneous_difference_ci"]
        task_row["meaningful_supported_improvement"] = bool(
            simultaneous and simultaneous[0] > 0 and task_row["difference"] >= minimum_graded_gain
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
        uncertainty_unit="program variant (all declared paired repeats resampled together), stratified by task",
        bootstrap_resamples=10000,
        analysis_seed=73021,
        simultaneous_confidence=simultaneous_confidence,
        comparison_family_size=family_size,
        minimum_graded_gain=minimum_graded_gain,
        environments_with_supported_gain=sum(
            t["meaningful_supported_improvement"] for t in tasks.values()
        ),
    )


def collect(directory, entry, adapter, config, expected_config_sha256):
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
    if (
        policy.get("config_sha256") != expected_config_sha256
        or policy.get("harness") != "mini-swe-agent"
        or policy.get("mini_version") != "2.4.6"
    ):
        raise ValueError("Policy did not use the frozen harness and configuration")
    sample = read_json(directory / "agent/mini-episode/sample.json")
    trajectory = read_json(directory / "agent/mini-episode/trajectory.json")
    verify_episode(sample, trajectory, config, entry["generation_seed"], expected)
    return dict(
        **entry,
        reward=reward,
        fully_correct=report["fully_correct"],
        policy_valid=report["policy_valid"],
        compiled=report.get("compiled", False),
        exit_status=sample["exit_status"],
        generated_tokens=sum(len(t["completion_ids"]) for t in sample["turns"]),
        truncated_turns=sum(t.get("truncated", False) for t in sample["turns"]),
        family_scores=report["family_scores"],
        turns=len(sample["turns"]),
        trial=str(directory),
    )


async def evaluate(training, output, split="test"):
    training, output = Path(training).resolve(), Path(output).resolve()
    manifest = read_json(training / "manifest.json")
    if split not in ("development", "test"):
        raise ValueError("Unknown comparison split")
    entries = manifest["development_entries" if split == "development" else "evaluation_entries"]
    if any(entry["instance"]["split"] != split for entry in entries):
        raise ValueError("Comparison plan contains a program from the wrong split")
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
        entries=entries,
        split=split,
        metric="cuda-repair-v1",
        config=manifest["config"],
        config_sha256=file_hash(training / "config.json"),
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
            row = collect(
                stored["trial"], entry, str(adapter), manifest["config"], frozen["config_sha256"]
            )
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
            name = f"{split}-{i:03d}-{entry['policy']}-a{attempt}"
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
                row = collect(
                    directory, entry, str(adapter), manifest["config"], frozen["config_sha256"]
                )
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
    primary = summarize(
        rows,
        frozen["entries"],
        comparison_family_size=manifest.get("comparison_family_size"),
        minimum_graded_gain=manifest.get("minimum_graded_gain", 0.05),
    )
    summary = dict(
        primary=primary,
        split=split,
        diagnostic_only=split == "development",
        training_updates=state["updates"],
        episodes=len(rows),
        metric="cuda-repair-v1",
        model=manifest["config"]["model"],
        revision=manifest["config"]["revision"],
    )
    write_json(output / "summary.json", summary)
    ci = primary["difference_ci95"]
    lines = [
        f"# Jetson CUDA repair: {split} base versus RL",
        "",
        f"Model: {summary['model']}. Verified RL updates: {state['updates']}.",
        "",
        f"Primary graded score: base **{primary['base']:.4f}**, RL **{primary['rl']:.4f}**, difference **{primary['difference']:+.4f}**.",
        f"95% paired program-cluster bootstrap interval: {ci if ci else 'unresolved'}. Outcome: **{primary['conclusion']}**.",
        "",
        "| Task | Base graded | RL graded | Graded gain | Simultaneous interval | Base fully correct | RL fully correct |",
        "|---|---:|---:|---:|---|---:|---:|",
    ]
    for task, row in primary["tasks"].items():
        bound = row["simultaneous_difference_ci"]
        rendered = f"[{bound[0]:+.4f}, {bound[1]:+.4f}]" if bound else "unresolved"
        lines.append(
            f"| {task} | {row['base']['mean_reward']:.4f} | {row['rl']['mean_reward']:.4f} | {row['difference']:+.4f} | {rendered} | {row['base']['fully_correct_rate']:.1%} | {row['rl']['fully_correct_rate']:.1%} |"
        )
    program_count = len({e["instance"]["id"] for e in frozen["entries"]})
    lines += [
        "",
        f"{len(rows)} episodes across {program_count} {split} program variants and {len(primary['tasks'])} operation contracts. Both policies use the same NF4 base, mini-swe-agent action/token/sampling budgets, Docker image, and correctness-only Harbor verifier. All planned attempts contribute; infrastructure failures abort the comparison.",
        "",
        f"Environment-level success requires at least {primary['minimum_graded_gain']:.0%} graded-score gain and a positive lower bound of the {primary['simultaneous_confidence']:.1%} paired program-cluster bootstrap interval (Bonferroni adjustment over {primary['comparison_family_size']} declared environments). {primary['environments_with_supported_gain']} environments meet this criterion. These are approximate bootstrap intervals, not exact coverage guarantees.",
        "",
        "Scope: synthetic CUDA repair within shared operation contracts, with held-out programs and seeds. This does not establish improvement on the original TopK/contours tasks or arbitrary CUDA programming. No speed claim is made. Pilot episodes are excluded, and the checkpoint rule and evaluation seeds were frozen before RL.",
        "",
    ]
    if split == "development":
        lines += [
            "This is a development diagnostic used to decide whether training needs revision. "
            "It is not the final held-out claim and cannot count toward demonstrated improvements.",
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
    parser.add_argument("--split", choices=["development", "test"], default="test")
    args = parser.parse_args()
    asyncio.run(evaluate(args.training, args.output, args.split))
