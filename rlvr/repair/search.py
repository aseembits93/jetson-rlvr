"""Serial, auditable base-only qualification for repair environments.

Waits for an existing calibration, then screens additional operation contracts.
The target counts candidates that pass both calibration and verifier robustness;
it never counts these as demonstrated RL improvements or starts training.
"""

import argparse
import fcntl
import hashlib
import importlib.metadata
from pathlib import Path
import subprocess
import sys
import time

from ..core import ROOT, load_config, read_json, write_json
from ..runtime import require_frozen_image
from .benchmark import source
from .calibrate import GATE, group_summary
from .difficulty import TASKS
from .grade import grade


QUALITY = dict(
    replay_identical_scores=True,
    fresh_input_seed_offset=300000000,
    require_fresh_deck_group_gate=True,
    minimum_valid_compiled_edited=6,
    episodes_per_candidate=8,
    heldout_used=False,
)


def code_hashes():
    paths = sorted((ROOT / "rlvr").rglob("*.py"))
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def runtime_versions():
    return {
        name: importlib.metadata.version(name)
        for name in ("torch", "bitsandbytes", "transformers", "peft", "mini-swe-agent")
    }


def wait_for_predecessor(path, state, output):
    while True:
        previous = read_json(path / "state.json")
        state.update(
            phase="waiting_for_existing_calibration",
            predecessor_status=previous["status"],
            predecessor_completed=previous.get("completed", 0),
        )
        write_json(output / "state.json", state)
        if previous["status"] == "complete":
            return
        if previous["status"] != "running":
            raise RuntimeError(f"Predecessor is {previous['status']}; inspect before continuing")
        time.sleep(20)


def prior_registry(path, config, target):
    """Carry all outcomes forward, auditing each promoted candidate's evidence."""
    from .experiment import POLICY_KEYS, verify_qualification

    path = Path(path).resolve()
    state = read_json(path / "state.json")
    if state["status"] not in ("needs_more_candidates", "candidate_target_reached"):
        raise ValueError("Prior search must be complete before continuing")
    summary = read_json(path / "summary.json")
    previous_config = read_json(path / "config.json")
    protocol = read_json(path / "protocol.json")
    if (
        state["target"] != target
        or summary["target"] != target
        or summary["heldout_used"]
        or protocol["config"] != previous_config
        or protocol["gate"] != GATE
        or protocol["quality"] != QUALITY
        or protocol["runtime"] != runtime_versions()
        or any(previous_config.get(k) != config.get(k) for k in POLICY_KEYS)
    ):
        raise ValueError("Prior search used a different target, policy, runtime, or holdout")
    registry = read_json(path / "registry.json")
    if (
        registry != summary["registry"]
        or len({r["task"] for r in registry}) != len(registry)
        or summary["selected_tasks"] != [r["task"] for r in registry if r["qualified"]]
        or state["qualified_candidates"] != sum(r["qualified"] for r in registry)
    ):
        raise ValueError("Prior search registry differs from its declared outcomes")
    if set(config["tasks"]) & {r["task"] for r in registry}:
        raise ValueError("New search candidates must not repeat an earlier operation contract")
    for row in registry:
        if row["qualified"]:
            verify_qualification(row, config)
    return registry


def wait_for_search(path, state, output):
    while True:
        previous = read_json(path / "state.json")
        state.update(
            phase="waiting_for_previous_search",
            predecessor_status=previous["status"],
            predecessor_qualified=previous.get("qualified_candidates", 0),
        )
        write_json(output / "state.json", state)
        if previous["status"] in ("needs_more_candidates", "candidate_target_reached"):
            return
        if previous["status"] != "running":
            raise RuntimeError(f"Prior search is {previous['status']}; inspect before continuing")
        time.sleep(20)


def quality_check(config, calibration, task, output):
    """Regrade identical artifacts, then a fresh development input seed.

    No new model generation and no held-out queries. This rejects accidental
    reward variation caused by race conditions or a particular random input deck.
    """
    output = Path(output)
    rows = [
        r for r in read_json(Path(calibration) / "episodes.json") if r["instance"]["task"] == task
    ]
    if len(rows) != QUALITY["episodes_per_candidate"]:
        raise ValueError("Confirmed candidate needs exactly eight calibration episodes")
    if len({r["instance"]["id"] for r in rows}) != 2:
        raise ValueError("Confirmation must use a different faulty program")
    evidence, fresh = [], []
    reasons = []
    useful_artifacts = sum(r["policy_valid"] and r["compiled"] and r["edited"] for r in rows)
    if useful_artifacts < QUALITY["minimum_valid_compiled_edited"]:
        reasons.append("too_few_valid_compiled_edited_artifacts")
    lock_path = Path(config.get("gpu_lock_path", ROOT / "artifacts/jetson-repair-gpu.lock"))
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for index, row in enumerate(rows):
            sample = read_json(Path(row["episode"]) / "sample.json")
            original = read_json(Path(row["episode"]) / "verifier.json")
            candidate = sample["source"] or "// invalid artifact\n"
            item = dict(
                instance=row["instance"], repeat=row["repeat"], original_reward=row["reward"]
            )
            for label, seed in [
                ("replay", row["input_seed"]),
                ("fresh", row["input_seed"] + QUALITY["fresh_input_seed_offset"]),
            ]:
                report_path = output / f"{index:02d}-{label}.json"
                report = grade(config, candidate, row["instance"], seed, report_path)
                item[label] = dict(
                    reward=report["reward"],
                    fully_correct=report["fully_correct"],
                    source_sha256=report["source_sha256"],
                    report=str(report_path),
                )
                if report["source_sha256"] != row["artifact_sha256"]:
                    raise ValueError("Calibration artifact changed before quality validation")
                if label == "replay" and report["reward"] != row["reward"]:
                    reasons.append(f"nonrepeatable_score:{index}")
                if label == "replay" and [c["passed"] for c in report["cases"]] != [
                    c["passed"] for c in original["cases"]
                ]:
                    reasons.append(f"nonrepeatable_cases:{index}")
                if (
                    report["policy_valid"] != row["policy_valid"]
                    or report.get("compiled", False) != row["compiled"]
                ):
                    reasons.append(f"nonrepeatable_artifact_validity:{index}:{label}")
                if label == "fresh":
                    fresh.append(
                        {
                            **row,
                            "input_seed": seed,
                            "reward": report["reward"],
                            "policy_valid": report["policy_valid"],
                            "compiled": report.get("compiled", False),
                            "fully_correct": report["fully_correct"],
                            "family_scores": report["family_scores"],
                        }
                    )
            evidence.append(item)
            write_json(output / "evidence.json", evidence)
        summaries = []
        for spec_id in sorted({r["instance"]["id"] for r in fresh}):
            group = [r for r in fresh if r["instance"]["id"] == spec_id]
            reference = grade(
                config,
                source(group[0]["instance"], True),
                group[0]["instance"],
                group[0]["input_seed"],
                output / f"{spec_id}-reference.json",
            )
            if reference["reward"] != 1:
                raise RuntimeError("Reference kernel failed the fresh development input deck")
            summary = group_summary(group)
            summaries.append(summary)
            if not summary["useful_signal"]:
                reasons.append(f"fresh_deck_gate:{spec_id}")
    result = dict(
        task=task,
        passed=not reasons,
        reasons=reasons,
        useful_artifacts=useful_artifacts,
        fresh_groups=summaries,
        heldout_used=False,
        evidence=evidence,
    )
    write_json(output / "summary.json", result)
    return result


def render(output, state, registry):
    selected = [r["task"] for r in registry if r["qualified"]]
    lines = [
        "# Jetson environment search",
        "",
        f"Status: **{state['status']}**; phase: **{state['phase']}**.",
        f"Validated calibration candidates: **{len(selected)}/{state['target']}**. "
        "Demonstrated held-out RL improvements: **0**.",
        "",
        "| Candidate | Calibration gate | Robustness | Qualified |",
        "|---|---|---|---|",
    ]
    for row in registry:
        lines.append(
            f"| {row['task']} | {'pass' if row['calibration_passed'] else 'fail'} | "
            f"{row['quality_status']} | {'yes' if row['qualified'] else 'no'} |"
        )
    lines += [
        "",
        f"Current candidate: {state.get('active_task', 'waiting')}.",
        "Every screened task remains in this registry. Selection uses base-only development data. "
        "Qualification is a feasibility result; RL benefit requires separate frozen training and "
        "equal-budget held-out Harbor evaluation. This search never starts training.",
        "",
    ]
    (output / "report.md").write_text("\n".join(lines))


def run(args):
    config = load_config(args.config)
    require_frozen_image(config)
    if not config.get("calibration_only") or any(t not in TASKS for t in config["tasks"]):
        raise ValueError("Environment search accepts calibration-only task configurations")
    if args.target < 1:
        raise ValueError("Target must be positive")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    prior_search = Path(args.prior_search).resolve() if args.prior_search else None
    predecessor = prior_search or (Path(args.predecessor).resolve() if args.predecessor else None)
    phase = (
        "waiting_for_previous_search"
        if prior_search
        else "waiting_for_existing_calibration"
        if predecessor
        else "base_calibration"
    )
    state = dict(
        status="running",
        phase=phase,
        target=args.target,
        qualified_candidates=0,
        demonstrated_improvements=0,
        updates=0,
        predecessor=str(predecessor) if predecessor else None,
        active_task=None,
    )
    write_json(output / "state.json", state)
    write_json(output / "config.json", config)
    hashes = code_hashes()
    runtime = runtime_versions()
    write_json(
        output / "protocol.json",
        dict(
            created_at=time.time(),
            config=config,
            target=args.target,
            candidates=config["tasks"],
            gate=GATE,
            quality=QUALITY,
            code_hashes=hashes,
            runtime=runtime,
            replay_checks=dict(identical_case_outcomes=True, repeatable_artifact_validity=True),
            predecessor=str(predecessor) if predecessor else None,
            prior_search=bool(prior_search),
            selection="first target candidates passing both frozen gates, preserving earlier batches",
            stopping="target reached or candidate list exhausted; never automatic RL training",
        ),
    )
    registry = []
    render(output, state, registry)
    if prior_search:
        wait_for_search(prior_search, state, output)
        registry = prior_registry(prior_search, config, args.target)
        state["qualified_candidates"] = sum(r["qualified"] for r in registry)
        write_json(output / "registry.json", registry)
        write_json(output / "state.json", state)
        render(output, state, registry)
    elif predecessor:
        wait_for_predecessor(predecessor, state, output)

    def inspect(calibration, task, cfg):
        summary = read_json(calibration / "summary.json")
        passed = task in summary["selected_tasks"]
        row = dict(
            task=task,
            calibration=str(calibration),
            calibration_passed=passed,
            quality_status="not_run",
            qualified=False,
            groups=[g for g in summary["groups"] if g["instance"]["task"] == task],
        )
        language_matches = cfg.get("language_version", "scalar-v1") == config.get(
            "language_version", "scalar-v1"
        )
        if passed and not language_matches:
            row["quality_status"] = "needs_current_language_calibration"
        if passed and language_matches:
            state.update(phase="candidate_robustness", active_task=task)
            write_json(output / "state.json", state)
            quality = quality_check(cfg, calibration, task, output / "quality" / task)
            row.update(
                quality_status="pass" if quality["passed"] else "fail",
                qualified=quality["passed"],
                quality_report=str(output / "quality" / task / "summary.json"),
            )
        registry.append(row)
        state["qualified_candidates"] = sum(r["qualified"] for r in registry)
        write_json(output / "registry.json", registry)
        write_json(output / "state.json", state)
        render(output, state, registry)

    if predecessor and not prior_search:
        old_config = read_json(predecessor / "config.json")
        # All future phases use the same physical GPU lock, even in a separate snapshot.
        old_config["gpu_lock_path"] = config["gpu_lock_path"]
        for task in old_config["tasks"]:
            inspect(predecessor, task, old_config)
    for index, task in enumerate(config["tasks"]):
        if state["qualified_candidates"] >= args.target:
            break
        if code_hashes() != hashes:
            raise ValueError("Search code changed after protocol freeze")
        if runtime_versions() != runtime:
            raise ValueError("Search runtime changed after protocol freeze")
        if any(row["task"] == task for row in registry):
            raise ValueError("Search tasks must not duplicate predecessor task names")
        task_config = {
            **config,
            "tasks": [task],
            "calibration_seed_offset": config.get("calibration_seed_offset", 0) + index * 1000003,
        }
        config_path = output / "candidate-configs" / f"{task}.json"
        write_json(config_path, task_config)
        calibration = output / "calibrations" / task
        state.update(
            phase="base_calibration", active_task=task, active_calibration=str(calibration)
        )
        write_json(output / "state.json", state)
        render(output, state, registry)
        with (output / f"{task}.log").open("x") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "rlvr.repair.calibrate",
                    "--config",
                    str(config_path),
                    "--output",
                    str(calibration),
                ],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        inspect(calibration, task, task_config)
    state.update(
        status="candidate_target_reached"
        if state["qualified_candidates"] >= args.target
        else "needs_more_candidates",
        phase="base_search_finished",
    )
    write_json(output / "state.json", state)
    write_json(
        output / "summary.json",
        dict(
            selected_tasks=[r["task"] for r in registry if r["qualified"]],
            target=args.target,
            screened_tasks=len(registry),
            registry=registry,
            heldout_used=False,
            demonstrated_improvements=0,
            next_step="Audit qualifications and freeze the training/Harbor experiment"
            if state["qualified_candidates"] >= args.target
            else "Continue with new development candidates",
        ),
    )
    render(output, state, registry)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    dependency = parser.add_mutually_exclusive_group()
    dependency.add_argument("--predecessor")
    dependency.add_argument("--prior-search")
    parser.add_argument("--output", required=True)
    parser.add_argument("--target", type=int, default=3)
    args = parser.parse_args()
    if Path(args.output).exists():
        parser.error("Use a new search directory; existing run state is preserved")
    try:
        run(args)
    except BaseException as error:
        path = Path(args.output) / "state.json"
        if path.exists():
            state = read_json(path)
            state.update(status="failed", error=f"{type(error).__name__}: {error}")
            write_json(path, state)
        raise
