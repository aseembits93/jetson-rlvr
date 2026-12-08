"""Release checks on an idle Jetson, using fresh policy and Harbor environments.

Package controls exercise the checked-in Harbor directories. Policy checks run
one real agent episode and a synthetic optimizer diagnostic, never an RL result.
"""

import argparse
import asyncio
import os
from pathlib import Path
import subprocess
import sys

from .core import ROOT, load_config, read_json, write_json
from .repair.benchmark import partial_control_source, validate_report
from .repair.difficulty import TASKS
from .repair.packages import SMOKE_SEED, check


async def oracle(package, output, name, seed):
    from harbor.models.trial.config import TrialConfig
    from harbor.trial.trial import Trial

    config = TrialConfig.model_validate(
        dict(
            task={"path": str(package)},
            trial_name=name,
            trials_dir=output,
            agent={"name": "oracle"},
            environment={"import_path": "rlvr.harbor_environment:JetsonDockerEnvironment"},
            verifier={"env": {"RLVR_EVALUATION_SEED": str(seed)}},
        )
    )
    trial = await Trial.create(config)
    result = await trial.run()
    write_json(output / name / "collected-result.json", result.model_dump(mode="json"))
    return result


async def packages(output):
    from .repair.harbor import trial

    check(ROOT / "tasks")
    rows = []
    for task in TASKS:
        package = ROOT / "tasks" / task
        spec = read_json(package / "instance.json")
        trials = output / task / "trials"
        write_json(output / "state.json", dict(status="running", task=task, phase="oracle"))
        result = await oracle(package, trials, "oracle", SMOKE_SEED)
        if result.exception_info is not None:
            raise RuntimeError(f"Oracle infrastructure error: {result.exception_info}")
        report = read_json(trials / "oracle/verifier/result.json")
        reward = validate_report(
            report, (package / "solution/submission.cu").read_text(), spec, SMOKE_SEED
        )
        if reward != 1 or result.verifier_result.rewards != {"reward": 1.0}:
            raise ValueError(f"Published oracle failed: {task}")
        rows.append(dict(task=task, control="oracle", reward=reward, cases=len(report["cases"])))
        for label, candidate in (
            ("starter", (package / "environment/app/submission.cu").read_text()),
            ("partial", partial_control_source(spec)),
            ("invalid", "// invalid artifact\n"),
        ):
            write_json(output / "state.json", dict(status="running", task=task, phase=label))
            artifact = output / task / f"{label}.cu"
            artifact.write_text(candidate)
            report = await trial(package, trials, label, SMOKE_SEED, diagnostic_source=artifact)
            reward = report["reward"]
            if label == "invalid":
                passed = reward == 0 and not report["policy_valid"]
            else:
                passed = report["policy_valid"] and report["compiled"] and reward < 1
                if label == "partial":
                    passed = passed and reward > 0
            if not passed:
                raise ValueError(f"Published {task} {label} control failed: {reward}")
            rows.append(dict(task=task, control=label, reward=reward, cases=len(report["cases"])))
            write_json(output / "controls.json", rows)
            print(rows[-1], flush=True)
    # A verifier configuration error must remain an infrastructure exception.
    # Keep the actual package unchanged and override only this trial's seed.
    write_json(output / "state.json", dict(status="running", phase="infrastructure_control"))
    trials = output / "infrastructure/trials"
    result = await oracle(ROOT / "tasks" / TASKS[0], trials, "invalid-seed", "invalid-release-seed")
    verifier = trials / "invalid-seed/verifier"
    logs = "\n".join(p.read_text(errors="replace") for p in verifier.glob("*.txt"))
    if (
        result.exception_info is None
        or result.verifier_result is not None
        or (verifier / "reward.txt").exists()
        or (verifier / "reward.json").exists()
        or "invalid int value" not in logs
    ):
        raise ValueError("Verifier configuration failure was not preserved without reward")
    summary = dict(
        passed=True,
        kind="published_harbor_package_controls",
        controls=rows,
        infrastructure_control=dict(
            injection="invalid verifier input seed",
            reward_absent=True,
            exception_type=result.exception_info.exception_type,
        ),
    )
    write_json(output / "summary.json", summary)
    write_json(output / "state.json", dict(status="complete", phase="package_checks_finished"))


def diagnostic_config(config_path, output):
    from .repair.environments import SUITE

    config = load_config(config_path)
    # The published smoke package is a public training example. Keep the
    # qualification config untouched and create a separate environment config
    # for this fixed diagnostic; no training or evaluation manifest is opened.
    config.update(calibration_only=False, environment_suite=SUITE, diagnostic_only=True)
    path = output / "diagnostic-config.json"
    write_json(path, config)
    return path, load_config(path)


def policy(config_path, output):
    from .repair.grade import grade
    from .repair.provenance import verify_episode

    config_path, config = diagnostic_config(Path(config_path).resolve(), output)

    def execute(arguments, name):
        write_json(output / "state.json", dict(status="running", phase=name))
        with (output / f"{name}.log").open("x") as log:
            subprocess.run(
                [sys.executable, "-u", *arguments],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )

    execute(["-m", "rlvr.run", "doctor", "--output", str(output / "doctor.json")], "doctor")
    execute(
        [
            "-m",
            "rlvr.worker",
            "smoke",
            "--config",
            str(config_path),
            "--tokens",
            str(config["max_prompt_tokens"] + config["max_new_tokens"]),
            "--completion-tokens",
            str(config["max_new_tokens"]),
            "--output",
            str(output / "optimizer-diagnostic"),
        ],
        "optimizer-diagnostic",
    )
    spec_path = ROOT / "tasks" / TASKS[0] / "instance.json"
    seed = 20261208
    episode = output / "mini-episode"
    execute(
        [
            "-m",
            "rlvr.repair.rollout",
            "--config",
            str(config_path),
            "--spec",
            str(spec_path),
            "--seed",
            str(seed),
            "--output",
            str(episode),
        ],
        "mini-episode",
    )
    sample = read_json(episode / "sample.json")
    verify_episode(sample, read_json(episode / "trajectory.json"), config, seed, None)
    if not sample["turns"]:
        raise ValueError("Installation check did not complete a model response")
    candidate = sample["source"] or "// invalid artifact\n"
    report = grade(config, candidate, read_json(spec_path), SMOKE_SEED, output / "verifier.json")
    optimizer = read_json(output / "optimizer-diagnostic/metadata.json")
    optimizer.pop("base_cache", None)
    summary = dict(
        passed=True,
        kind="fresh_environment_installation_check",
        model=config["model"],
        revision=config["revision"],
        interpreter_is_venv=sys.prefix != sys.base_prefix,
        user_site_disabled=os.environ.get("PYTHONNOUSERSITE") == "1",
        optimizer_diagnostic=optimizer,
        mini_episode=dict(
            task=TASKS[0],
            seed=seed,
            turns=len(sample["turns"]),
            exit_status=sample["exit_status"],
            reward=report["reward"],
            policy_valid=report["policy_valid"],
            compiled=report.get("compiled", False),
        ),
        rl_improvement_claimed=False,
    )
    if not summary["interpreter_is_venv"]:
        raise ValueError("Use the newly installed policy virtual environment")
    write_json(output / "summary.json", summary)
    write_json(output / "state.json", dict(status="complete", phase="policy_checks_finished"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("packages", "policy"))
    parser.add_argument("--config", help="Prepared config; required for policy checks")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.mode == "policy" and not args.config:
        parser.error("policy requires --config")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    try:
        if args.mode == "packages":
            asyncio.run(packages(output))
        else:
            policy(args.config, output)
    except BaseException as error:
        write_json(
            output / "state.json", dict(status="failed", error=f"{type(error).__name__}: {error}")
        )
        raise


if __name__ == "__main__":
    main()
