"""Harbor packages and actual trials for CUDA repair; no second scoring path."""

import argparse
import asyncio
import hashlib
from pathlib import Path

from ..core import read_json, write_json
from .benchmark import instruction, partial_control_source, source, validate_report
from .grade import stage_tests


def stage(target, spec, image):
    target = Path(target)
    target.mkdir(parents=True, exist_ok=False)
    (target / "instruction.md").write_text(instruction(spec))
    stage_tests(target / "tests", spec)
    write_json(target / "instance.json", spec)
    environment = target / "environment"
    environment.mkdir()
    (environment / "docker-compose.yaml").write_text(
        "services:\n  main:\n"
        + f'    image: "{image}"\n'
        + '    command: ["sleep", "infinity"]\n    runtime: nvidia\n    working_dir: /app\n'
        "    network_mode: none\n    cap_drop: [NET_RAW]\n"
        '    security_opt: ["no-new-privileges:true"]\n'
        "    environment:\n      NVIDIA_VISIBLE_DEVICES: all\n      NVIDIA_DRIVER_CAPABILITIES: compute,utility\n"
    )
    (target / "task.toml").write_text(
        'schema_version = "1.4"\nartifacts = ["/app/submission.cu"]\n\n'
        f'[task]\nname = "cuda-repair-v1/{spec["id"]}"\n'
        '[metadata]\nmetric = "cuda-repair-v1"\n'
        "[agent]\ntimeout_sec = 2100.0\n"
        '[verifier]\ntimeout_sec = 600.0\nenvironment_mode = "separate"\nuser = "root"\n'
        f'[environment]\ndocker_image = "{image}"\n'
        'cpus = 4\nmemory_mb = 3072\nnetwork_mode = "no-network"\n'
    )
    return target


async def trial(
    package,
    output,
    name,
    input_seed,
    *,
    config_path=None,
    generation_seed=None,
    adapter=None,
    diagnostic_source=None,
):
    from harbor.models.trial.config import TrialConfig
    from harbor.trial.trial import Trial

    package = Path(package).resolve()
    output = Path(output).resolve()
    spec = read_json(package / "instance.json")
    if diagnostic_source is not None:
        agent = dict(
            import_path="rlvr.harbor_agent:DiagnosticArtifactAgent",
            kwargs=dict(
                submission=str(Path(diagnostic_source).resolve()), target="/app/submission.cu"
            ),
        )
    else:
        config = read_json(config_path)
        agent = dict(
            import_path="rlvr.harbor_agent:MiniQLoRAAgent",
            model_name=config["model"],
            skip_model_parsing=True,
            kwargs=dict(
                training_config=str(Path(config_path).resolve()),
                task_id=spec["task"],
                generation_seed=generation_seed,
                adapter=adapter,
                repair_spec_path=str(package / "instance.json"),
            ),
        )
    cfg = TrialConfig.model_validate(
        dict(
            task={"path": str(package)},
            trial_name=name,
            trials_dir=output,
            agent=agent,
            environment={"import_path": "rlvr.harbor_environment:JetsonDockerEnvironment"},
            verifier={"env": {"RLVR_EVALUATION_SEED": str(input_seed)}},
        )
    )
    instance = await Trial.create(cfg)
    result = await instance.run()
    directory = output / name
    write_json(directory / "collected-result.json", result.model_dump(mode="json"))
    if result.exception_info is not None:
        raise RuntimeError(f"Harbor infrastructure error: {result.exception_info}")
    report = read_json(directory / "verifier/result.json")
    artifact = (
        Path(diagnostic_source) if diagnostic_source else directory / "agent/final-submission.cu"
    )
    reward = validate_report(report, artifact.read_text(), spec, input_seed)
    if result.verifier_result.rewards != {"reward": reward}:
        raise ValueError("Harbor reward-file result differs from protected case ledger")
    if diagnostic_source is None:
        policy = read_json(directory / "agent/policy.json")
        if (
            policy["generation_seed"] != generation_seed
            or policy["adapter"] != adapter
            or policy["system_prompt_version"] != "cuda-repair-v1"
            or policy.get("config_sha256")
            != hashlib.sha256(Path(config_path).read_bytes()).hexdigest()
        ):
            raise ValueError("Harbor policy provenance mismatch")
    return report


async def control(args):
    from .benchmark import instances

    config = read_json(args.config)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    spec = instances("pilot")[0]
    package = stage(output / "task", spec, config["agent_image"])
    rows = []
    for label, candidate in [
        ("correct", source(spec, True)),
        ("broken", source(spec)),
        ("invalid", "// invalid artifact\n"),
    ]:
        path = output / f"{label}.cu"
        path.write_text(candidate)
        report = await trial(package, output / "trials", label, 123456, diagnostic_source=path)
        if label == "correct" and report["reward"] != 1:
            raise ValueError("Positive Harbor control failed")
        if label != "correct" and report["reward"] != 0:
            raise ValueError("Negative Harbor control failed")
        rows.append(dict(label=label, reward=report["reward"]))
    write_json(output / "controls.json", rows)
    print(rows, flush=True)


async def environment_controls(args):
    from .environments import instances

    config = read_json(args.config)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for task in config["tasks"]:
        spec = instances("train", (task,))[0]
        package = stage(output / task / "task", spec, config["agent_image"])
        for label, candidate in [
            ("correct", source(spec, True)),
            ("partial", partial_control_source(spec)),
            ("invalid", "// invalid artifact\n"),
        ]:
            path = output / task / f"{label}.cu"
            path.write_text(candidate)
            report = await trial(
                package, output / task / "trials", label, 1110000000, diagnostic_source=path
            )
            if (
                (label == "correct" and report["reward"] != 1)
                or (label == "invalid" and report["reward"] != 0)
                or (label == "partial" and not 0 < report["reward"] < 1)
            ):
                raise ValueError(f"Harbor {task} {label} reward-file control failed")
            rows.append(
                dict(
                    task=task,
                    instance=spec,
                    label=label,
                    reward=report["reward"],
                    artifact=str(path),
                    trial=str(output / task / "trials" / label),
                )
            )
            write_json(output / "controls.json", rows)
            print(rows[-1], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--environment-controls", action="store_true")
    args = parser.parse_args()
    asyncio.run(environment_controls(args) if args.environment_controls else control(args))
