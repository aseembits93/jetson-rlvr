"""Audited handoff from qualified environments to RL and Harbor.

No candidate is promoted from a summary flag alone. Replay the saved verifier
ledgers, declare all programs/seeds before optimization, and keep the final
holdout unopened when development evidence calls for another training revision.
"""

import argparse
import fcntl
import hashlib
import importlib.metadata
from pathlib import Path
import subprocess
import time

from ..core import ROOT, load_config, read_json, write_json
from ..runtime import harbor_python
from .benchmark import VERSION, math_control_source, source, validate_report
from .calibrate import group_summary
from .environments import SUITE, instances
from .grade import grade
from .provenance import verify_episode
from .search import QUALITY, runtime_versions
from .train import code_hashes, file_hash, pin_base, train


POLICY_KEYS = (
    "model",
    "revision",
    "max_prompt_tokens",
    "max_new_tokens",
    "temperature",
    "lora_rank",
    "lora_alpha",
    "lora_targets",
    "seed",
    "harness",
    "mini_swe_agent_version",
    "agent_step_limit",
    "agent_wall_time_seconds",
    "agent_command_timeout_seconds",
    "observation_char_limit",
    "agent_image",
    "system_prompt_version",
    "language_version",
)
DEVELOPMENT_GATE = dict(minimum_macro_gain=0.05, maximum_environment_regression=0.05)
TRAINING_VARIANT_ORDER = (5, 6, 7, 0, 1, 2, 3, 4)


def verify_qualification(record, expected_config):
    """Recompute the original and fresh-deck gates from the protected reports."""
    if (
        not record["qualified"]
        or not record["calibration_passed"]
        or record["quality_status"] != "pass"
    ):
        raise ValueError("Candidate did not pass calibration and robustness")
    hashes = {}

    def read(path):
        path = Path(path)
        value = read_json(path)
        hashes[str(path.resolve())] = file_hash(path)
        return value

    calibration = Path(record["calibration"])
    cfg = read(calibration / "config.json")
    if any(cfg.get(key) != expected_config.get(key) for key in POLICY_KEYS):
        raise ValueError("Qualified policy or harness differs from the experiment")
    if not cfg.get("calibration_only") or cfg.get("language_version") != "cuda-scalar-v2":
        raise ValueError("Need current-language base-only calibration")
    task = record["task"]
    protocol = read(calibration / "protocol.json")
    if protocol["config"] != cfg or protocol["gate"]["version"] != "within-instance-v2":
        raise ValueError("Calibration configuration or gate changed after declaration")
    quality = read(record["quality_report"])
    if not quality["passed"] or quality["reasons"] or quality["heldout_used"]:
        raise ValueError("Quality validation was incomplete or used the final holdout")
    rows = [r for r in read(calibration / "episodes.json") if r["instance"]["task"] == task]
    if len(rows) != 8 or len(quality["evidence"]) != 8:
        raise ValueError("Need all eight original and replayed episodes")
    original, fresh = [], []
    for row, evidence in zip(rows, quality["evidence"]):
        if evidence["instance"] != row["instance"] or evidence["repeat"] != row["repeat"]:
            raise ValueError("Quality replay differs from the calibrated episode")
        sample = read(Path(row["episode"]) / "sample.json")
        trajectory = read(Path(row["episode"]) / "trajectory.json")
        verify_episode(sample, trajectory, cfg, row["generation_seed"], None)
        if len(sample["turns"]) != row["turns"]:
            raise ValueError("Calibration trajectory length differs from the saved episode")
        candidate = sample["source"] or "// invalid artifact\n"
        spec, seed = row["instance"], row["input_seed"]
        if spec["split"] != "calibration" or spec.get("language_version") != "cuda-scalar-v2":
            raise ValueError("Unexpected calibration program")
        if (
            spec not in protocol["instances"]
            or protocol["source_hashes"].get(spec["id"])
            != hashlib.sha256(source(spec).encode()).hexdigest()
        ):
            raise ValueError("Calibration starter differs from the declared program")
        offset = cfg.get("calibration_seed_offset", 0)
        task_index = cfg["tasks"].index(task)
        if (
            seed != offset + 82000000 + task_index * 104729 + spec["variant"] * 1009
            or row["generation_seed"]
            != offset
            + 92000000
            + task_index * 100003
            + spec["variant"] * 10007
            + row["repeat"] * 1009
        ):
            raise ValueError("Calibration seeds differ from the declared generation plan")
        report = read(Path(row["episode"]) / "verifier.json")
        reward = validate_report(report, candidate, spec, seed)
        if (
            report["source_sha256"] != row["artifact_sha256"]
            or reward != row["reward"]
            or report["policy_valid"] != row["policy_valid"]
            or report.get("compiled", False) != row["compiled"]
            or report["fully_correct"] != row["fully_correct"]
            or row["edited"] != (candidate != source(spec))
        ):
            raise ValueError("Saved calibration row disagrees with verifier evidence")
        original.append(row)
        for label, expected_seed in [
            ("replay", seed),
            ("fresh", seed + QUALITY["fresh_input_seed_offset"]),
        ]:
            measured = read(evidence[label]["report"])
            measured_reward = validate_report(measured, candidate, spec, expected_seed)
            if measured_reward != evidence[label]["reward"]:
                raise ValueError("Saved quality summary disagrees with case ledger")
            if (
                measured["policy_valid"] != row["policy_valid"]
                or measured.get("compiled", False) != row["compiled"]
            ):
                raise ValueError("Artifact validity or compilation was not repeatable")
            if label == "replay":
                if measured_reward != reward or [c["passed"] for c in measured["cases"]] != [
                    c["passed"] for c in report["cases"]
                ]:
                    raise ValueError("Calibrated correctness was not repeatable case by case")
            else:
                fresh.append(
                    {
                        **row,
                        "input_seed": expected_seed,
                        "reward": measured_reward,
                        "fully_correct": measured["fully_correct"],
                        "family_scores": measured["family_scores"],
                    }
                )
    if (
        sum(r["policy_valid"] and r["compiled"] and r["edited"] for r in rows)
        < QUALITY["minimum_valid_compiled_edited"]
    ):
        raise ValueError("Too few genuine edited and compiling calibration solutions")
    for measured in (original, fresh):
        ids = sorted({r["instance"]["id"] for r in measured})
        if len(ids) != 2:
            raise ValueError("Need two distinct calibration variants")
        for spec_id in ids:
            if not group_summary([r for r in measured if r["instance"]["id"] == spec_id])[
                "useful_signal"
            ]:
                raise ValueError("Recomputed within-instance gate failed")
    return dict(
        task=task,
        evidence_files=hashes,
        original_groups=[
            group_summary([r for r in original if r["instance"]["id"] == spec_id])
            for spec_id in sorted({r["instance"]["id"] for r in original})
        ],
    )


def select_qualified(search, target=3, accept_smaller_search=False):
    search = Path(search).resolve()
    state = read_json(search / "state.json")
    if type(target) is not int or target < 1:
        raise ValueError("Experiment target must be a positive integer")
    if accept_smaller_search:
        # Explicit scope revision after an exhausted search. Keep every qualified
        # task, and preserve the original search target and all rejections.
        if state["status"] != "needs_more_candidates" or state["target"] <= target:
            raise ValueError("A smaller scope requires an exhausted larger search")
    elif state["status"] != "candidate_target_reached":
        raise ValueError("Search has not reached its candidate target")
    elif state["target"] != target:
        raise ValueError("Search target differs from the requested experiment")
    if state["qualified_candidates"] != target:
        raise ValueError("Experiment must include every qualified candidate")
    summary = read_json(search / "summary.json")
    tasks = summary["selected_tasks"]
    if (
        len(tasks) != target
        or len(set(tasks)) != target
        or summary["heldout_used"]
        or summary["target"] != state["target"]
    ):
        raise ValueError("Need the declared distinct candidates selected without held-out queries")
    registry = read_json(search / "registry.json")
    if len({row["task"] for row in registry}) != len(registry):
        raise ValueError("Candidate registry contains duplicate tasks")
    selected = [row for row in registry if row["qualified"]]
    if [row["task"] for row in selected] != tasks:
        raise ValueError("Search summary and complete candidate registry disagree")
    cfg = read_json(search / "config.json")
    protocol = read_json(search / "protocol.json")
    if protocol["config"] != cfg or protocol["runtime"] != runtime_versions():
        raise ValueError("Search configuration or model runtime changed before the handoff")
    evidence = [verify_qualification(row, cfg) for row in selected]
    return cfg, tasks, evidence


def schedule(tasks, groups_per_environment=12, group_size=4):
    """Pure deterministic plan; all seed domains are disjoint from calibration."""
    if groups_per_environment < 1 or group_size < 2:
        raise ValueError("Invalid training budget")
    programs = {split: instances(split, tasks) for split in ("train", "development", "test")}
    grouped = {task: [s for s in programs["train"] if s["task"] == task] for task in tasks}
    groups = []
    for step in range(len(tasks) * groups_per_environment):
        task = tasks[step % len(tasks)]
        # Calibration uses multiple faults. Start with the corresponding level
        # of difficulty before constant-reward patience can stop the curriculum.
        variant = TRAINING_VARIANT_ORDER[(step // len(tasks)) % len(TRAINING_VARIANT_ORDER)]
        spec = grouped[task][variant]
        groups.append(
            dict(
                step=step,
                instance=spec,
                input_seed=1200000000 + step * 104729,
                generation_seeds=[1300000000 + step * 100003 + i * 1009 for i in range(group_size)],
            )
        )

    def paired(split, repeats, input_base, generation_base):
        entries = []
        for index, spec in enumerate(programs[split]):
            for repeat in range(repeats):
                for policy in ("base", "rl") if (index + repeat) % 2 == 0 else ("rl", "base"):
                    entries.append(
                        dict(
                            instance=spec,
                            repeat=repeat,
                            policy=policy,
                            input_seed=input_base + index * 104729 + repeat * 1009,
                            generation_seed=generation_base + index * 100003 + repeat * 1009,
                        )
                    )
        return entries

    return dict(
        programs=programs,
        training_groups=groups,
        training_variant_order=list(TRAINING_VARIANT_ORDER),
        development_entries=paired("development", 1, 1400000000, 1500000000),
        evaluation_entries=paired("test", 3, 1700000000, 1800000000),
    )


def controls(config, plan, output):
    rows = []
    for index, spec in enumerate(s for split in plan["programs"].values() for s in split):
        for correct in (True, False):
            candidate = source(spec, correct)
            path = output / f"{spec['id']}-{correct}.json"
            report = grade(config, candidate, spec, 1000000000 + index * 1009, path)
            if (correct and report["reward"] != 1) or (not correct and report["reward"] == 1):
                raise RuntimeError(
                    f"Environment CUDA control failed: {spec['id']}, correct={correct}"
                )
            rows.append(
                dict(
                    instance=spec,
                    correct=correct,
                    source_sha256=report["source_sha256"],
                    reward=report["reward"],
                    report=str(path),
                )
            )
        write_json(output / "controls.json", rows)
    for task in config["tasks"]:
        spec = next(s for s in plan["programs"]["train"] if s["task"] == task)
        result = grade(
            config, math_control_source(spec), spec, 1100000000, output / f"{task}-scalar-math.json"
        )
        if result["reward"] != 1:
            raise RuntimeError("CUDA scalar-math environment control failed")
    return rows


def development_ready(summary):
    primary = summary["primary"]
    return primary["difference"] >= DEVELOPMENT_GATE["minimum_macro_gain"] and all(
        row["difference"] >= -DEVELOPMENT_GATE["maximum_environment_regression"]
        for row in primary["tasks"].values()
    )


def wait_for_qualified(search, target, status_path):
    """Wait without loading a model; run() still audits all evidence afterward."""
    search = Path(search).resolve()
    previous = None
    while True:
        state = read_json(search / "state.json")
        if state["target"] != target:
            raise ValueError("Search target changed while waiting for qualification")
        progress = dict(
            status="waiting_for_search",
            search=str(search),
            target=target,
            qualified_candidates=state["qualified_candidates"],
            search_status=state["status"],
            search_phase=state["phase"],
            active_task=state.get("active_task"),
            training_started=False,
        )
        if state["status"] == "candidate_target_reached":
            if state["qualified_candidates"] != target:
                raise ValueError("Finished search did not identify the declared target")
            progress["status"] = "ready_for_evidence_audit"
            write_json(status_path, progress)
            return
        if state["status"] != "running":
            progress.update(
                status="not_qualified",
                reason=f"Search ended without {target} qualified environments",
            )
            write_json(status_path, progress)
            raise ValueError(f"Search ended as {state['status']}; no training was launched")
        if progress != previous:
            write_json(status_path, progress)
            print(progress, flush=True)
            previous = progress
        time.sleep(20)


def run(args):
    search = Path(args.search).resolve()
    base_config, tasks, qualifications = select_qualified(
        search, args.target, args.accept_smaller_search
    )
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = {
        k: v
        for k, v in base_config.items()
        if k not in ("calibration_only", "calibration_suite", "calibration_seed_offset")
    }
    config.update(
        tasks=tasks, environment_suite=SUITE, steps=args.groups_per_environment * len(tasks)
    )
    config, identity, base_files = pin_base(config)
    write_json(output / "policy-config.json", config)
    load_config(output / "policy-config.json")
    harbor_interpreter = harbor_python(config, args.harbor_python)
    plan = schedule(tasks, args.groups_per_environment, config["group_size"])
    hashes = code_hashes()
    plan.update(
        created_at=time.time(),
        config=config,
        code_hashes=hashes,
        runtime=runtime_versions(),
        search=str(search),
        qualifications=qualifications,
        base_identity=identity,
        selection=dict(
            original_search_target=read_json(search / "state.json")["target"],
            experiment_target=args.target,
            accept_smaller_search=args.accept_smaller_search,
            search_files={
                name: file_hash(search / name)
                for name in (
                    "state.json",
                    "summary.json",
                    "registry.json",
                    "config.json",
                    "protocol.json",
                )
            },
        ),
        base_cache_files=base_files,
        checkpoint_selection=f"last real update within {config['steps']} groups; "
        f"stop after {config['zero_variance_patience']} consecutive zero-variance groups",
        development_gate=DEVELOPMENT_GATE,
        comparison_family_size=args.target,
        minimum_graded_gain=0.05,
        program_hashes={
            s["id"]: hashlib.sha256(source(s).encode()).hexdigest()
            for split in plan["programs"].values()
            for s in split
        },
    )
    write_json(output / "plan.json", plan)
    state = dict(
        status="running",
        phase="environment_controls",
        selected_tasks=tasks,
        training_run=str(output / "training"),
        updates=0,
        heldout_opened=False,
    )
    write_json(output / "state.json", state)
    if getattr(args, "wait_for_search", False):
        write_json(
            output.with_suffix(".handoff.json"),
            dict(
                status="experiment_running",
                experiment=str(output),
                state_file=str(output / "state.json"),
            ),
        )
    with Path(config["gpu_lock_path"]).open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        checked = controls(config, plan, output / "controls")
        state["phase"] = "harbor_controls"
        write_json(output / "state.json", state)
        subprocess.run(
            [
                harbor_interpreter,
                "-u",
                "-m",
                "rlvr.repair.harbor",
                "--config",
                str(output / "policy-config.json"),
                "--environment-controls",
                "--output",
                str(output / "harbor-controls"),
            ],
            cwd=ROOT,
            check=True,
        )
        if code_hashes() != hashes or runtime_versions() != plan["runtime"]:
            raise ValueError("Experiment code or runtime changed during preflight")
        training = output / "training"
        training.mkdir()
        write_json(training / "config.json", config)
        manifest = {
            **plan,
            "version": VERSION,
            "mini_version": importlib.metadata.version("mini-swe-agent"),
            "control_evidence": checked,
            "max_infrastructure_attempts": 2,
            "harbor_controls_sha256": file_hash(output / "harbor-controls/controls.json"),
            "primary_metric": "Equal-environment mean family-balanced graded correctness",
            "uncertainty": f"Paired program-cluster bootstrap; environment claims adjusted across {len(tasks)} tasks",
        }
        write_json(training / "manifest.json", manifest)
        state["phase"] = "training"
        write_json(output / "state.json", state)
        trained = train(training)
        state["updates"] = trained["updates"]
        if not trained["updates"]:
            state.update(status="no_learning_signal", phase="training_finished")
            write_json(output / "state.json", state)
            return
        state["phase"] = "development_evaluation"
        write_json(output / "state.json", state)
        subprocess.run(
            [
                harbor_interpreter,
                "-u",
                "-m",
                "rlvr.repair.evaluate",
                "--training",
                str(training),
                "--split",
                "development",
                "--output",
                str(output / "development"),
            ],
            cwd=ROOT,
            check=True,
        )
        if not development_ready(read_json(output / "development/summary.json")):
            state.update(
                status="needs_training_revision",
                phase="development_finished",
                reason="Development gain gate failed; final held-out model episodes were not queried.",
            )
            write_json(output / "state.json", state)
            return
        state.update(phase="heldout_evaluation", heldout_opened=True)
        write_json(output / "state.json", state)
        subprocess.run(
            [
                harbor_interpreter,
                "-u",
                "-m",
                "rlvr.repair.evaluate",
                "--training",
                str(training),
                "--split",
                "test",
                "--output",
                str(output / "evaluation"),
            ],
            cwd=ROOT,
            check=True,
        )
        result = read_json(output / "evaluation/summary.json")
        state.update(
            status="complete",
            phase="evaluation_finished",
            environments_with_supported_gain=result["primary"]["environments_with_supported_gain"],
        )
        write_json(output / "state.json", state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--search", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--target", type=int, default=3)
    parser.add_argument("--groups-per-environment", type=int, default=12)
    parser.add_argument(
        "--harbor-python", help="Defaults to prepared config or ~/harbor-venv/bin/python"
    )
    parser.add_argument("--wait-for-search", action="store_true")
    parser.add_argument(
        "--accept-smaller-search",
        action="store_true",
        help="Explicitly keep all qualified candidates from an exhausted larger search",
    )
    args = parser.parse_args()
    if args.accept_smaller_search and args.wait_for_search:
        parser.error("--accept-smaller-search requires an already completed search")
    handoff = Path(args.output).with_suffix(".handoff.json")
    # Never overwrite a previous run's terminal status on a repeated invocation.
    if Path(args.output).exists() or (args.wait_for_search and handoff.exists()):
        parser.error("Use a new experiment directory")
    try:
        if args.wait_for_search:
            waiting_code, waiting_runtime = code_hashes(), runtime_versions()
            wait_for_qualified(args.search, args.target, handoff)
            if code_hashes() != waiting_code or runtime_versions() != waiting_runtime:
                raise ValueError("Experiment code or runtime changed while waiting")
        run(args)
        if args.wait_for_search:
            write_json(
                handoff,
                dict(
                    status="finished",
                    experiment=str(Path(args.output).resolve()),
                    experiment_status=read_json(Path(args.output) / "state.json")["status"],
                ),
            )
    except BaseException as error:
        if args.wait_for_search and handoff.exists():
            state = read_json(handoff)
            if state["status"] != "not_qualified":
                state.update(status="failed", error=f"{type(error).__name__}: {error}")
                write_json(handoff, state)
        path = Path(args.output) / "state.json"
        if path.exists():
            state = read_json(path)
            state.update(status="failed", error=f"{type(error).__name__}: {error}")
            write_json(path, state)
        training = Path(args.output) / "training/state.json"
        if training.exists():
            state = read_json(training)
            if state["status"] == "running":
                state.update(status="failed", error=f"{type(error).__name__}: {error}")
                write_json(training, state)
        raise
