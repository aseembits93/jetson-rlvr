"""Run a diagnostic artifact through a real Harbor trial and protected test.sh."""

import argparse
import asyncio
from pathlib import Path

from .core import read_json, write_json
from .family_rewards import score


async def trial(args):
    from harbor.models.trial.config import TrialConfig
    from harbor.trial.trial import Trial

    directory = Path(args.output).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    config = TrialConfig.model_validate(
        dict(
            task={"path": str(Path(args.tasks).resolve() / args.task)},
            trial_name="control",
            trials_dir=directory,
            agent=dict(
                import_path="rlvr.harbor_agent:DiagnosticArtifactAgent",
                kwargs={"submission": str(Path(args.submission).resolve())},
            ),
            environment={"import_path": "rlvr.harbor_environment:JetsonDockerEnvironment"},
            verifier={"env": {"RLVR_EVALUATION_SEED": str(args.seed)}},
        )
    )
    instance = await Trial.create(config)
    result = await instance.run()
    write_json(directory / "harbor-result.json", result.model_dump(mode="json"))
    logdir = directory / "control" / "verifier"
    report = read_json(logdir / "result.json")
    expected = score(report, args.task)
    actual = float((logdir / "reward.txt").read_text())
    if actual != expected["score"] or result.verifier_result.rewards != {"reward": actual}:
        raise ValueError("Harbor did not collect the protected family-balanced scalar")
    print(
        dict(
            diagnostic_only=True,
            task=args.task,
            harbor_reward=actual,
            correctness=report["correctness"],
            policy_eligible=expected["policy_eligible"],
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--submission", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    asyncio.run(trial(parser.parse_args()))
