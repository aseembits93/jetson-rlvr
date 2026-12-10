"""2,000 fresh T4 rollouts; development selection; sealed Jetson final handoff."""

import argparse
import fcntl
import hashlib
from pathlib import Path
from statistics import mean
import time

from ..core import ROOT, load_config, read_json, write_json
from ..frozen_base import verify as verify_base
from ..repair.benchmark import source, validate_report
from ..repair.grade import grade
from ..repair.train import file_hash
from .conformance import compare as compare_conformance
from .metrics import compare_training
from .short_patch import prompt
from .tasks import instances

CHECKPOINT_GROUPS = (25, 63, 125, 250)  # 200, 504, 1000, 2000 fresh rollouts.


def hashes():
    from ..repair.train import code_hashes

    return {
        **code_hashes(),
        **{
            str(p.relative_to(ROOT)): file_hash(p)
            for p in sorted((ROOT / "rlvr/learning").glob("*.py"))
        },
    }


def train_specs():
    return [instances("train")[i] for i in (3, 6)]


def compare_rows(base, tuned):
    result = compare_training(base, tuned)
    result["by_program"] = {a["instance"]["id"]: dict(instance=a["instance"]) for a in base}
    for name, part in result["by_program"].items():
        aa = [x for x in base if x["instance"]["id"] == name]
        bb = [x for x in tuned if x["instance"]["id"] == name]
        part.update(
            base=mean(x["reward"] for x in aa),
            tuned=mean(x["reward"] for x in bb),
            difference=mean(y["reward"] - x["reward"] for x, y in zip(aa, bb)),
        )
    result["uncertainty_note"] = (
        "Paired seed bootstrap within each fixed repair program; "
        "excludes training-run variance and generalization beyond the frozen program suite."
    )
    return result


def select_checkpoint(checkpoints):
    # Development reward only; training scores and final-test outcomes never select.
    return max(checkpoints, key=lambda x: (x["development"]["rl"], -x["rollouts"]))


class LongRun:
    def __init__(self, out, cfg, manifest):
        self.out, self.cfg, self.manifest = out, cfg, manifest
        self.started = time.monotonic()
        self.deadline = self.started + 48 * 3600
        self.state = dict(
            status="running",
            phase="initializing",
            episodes=0,
            groups_completed=0,
            training_rollouts=0,
            groups_planned=250,
            rollouts_planned=2000,
            accepted_updates=0,
            heldout_opened=False,
            learning_rate=cfg["learning_rate"],
        )

    def status(self, **fields):
        self.state.update(fields, elapsed_seconds=time.monotonic() - self.started)
        write_json(self.out / "state.json", self.state)

    def check(self):
        if hashes() != self.manifest["code_hashes"]:
            raise ValueError("Frozen runtime source changed")
        if time.monotonic() > self.deadline:
            raise TimeoutError("48-hour run budget exhausted")

    def rollout(self, pool, spec, directory, generation_seed, input_seed, collect=False):
        from ..mini_rollout import episode
        from ..repair.provenance import verify_episode

        self.check()
        if spec["split"] == "test" and not self.state["heldout_opened"]:
            raise ValueError("Final test programs are sealed on the training host")
        cfg = {**self.cfg, "collect_logprobs": collect}
        cfgpath = self.out / ("training-config.json" if collect else "evaluation-config.json")
        started = time.monotonic()
        sample = episode(
            cfg,
            cfgpath,
            spec["task"],
            pool.adapter,
            directory,
            generation_seed,
            model_factory=pool.factory,
            repair_spec=spec,
        )
        trajectory = read_json(directory / "trajectory.json")
        verify_episode(sample, trajectory, cfg, generation_seed, pool.adapter)
        messages = [{k: x[k] for k in ("role", "content")} for x in trajectory["messages"][:2]]
        if messages != prompt(spec, allow_evaluation=True) or len(sample["turns"]) != 1:
            raise ValueError("Episode prompt/action budget departed from frozen contract")
        candidate = sample["source"] or "// invalid artifact\n"
        report = grade(cfg, candidate, spec, input_seed, directory / "verifier.json")
        sample.update(
            reward=validate_report(report, candidate, spec, input_seed),
            verifier_report=str(directory / "verifier.json"),
            input_seed=input_seed,
            generation_seed=generation_seed,
            seconds=time.monotonic() - started,
        )
        write_json(directory / "graded-sample.json", sample)
        self.status(episodes=self.state["episodes"] + 1)
        return sample, dict(
            instance=spec,
            input_seed=input_seed,
            generation_seed=generation_seed,
            reward=sample["reward"],
            adapter=pool.adapter,
            config_sha256=file_hash(cfgpath),
            source_sha256=hashlib.sha256(candidate.encode()).hexdigest(),
            source_unchanged=candidate == source(spec),
            policy_valid=report["policy_valid"],
            seconds=sample["seconds"],
            generated_tokens=len(sample["turns"][0]["completion_ids"]),
            trial=str(directory),
        )

    def evaluate(self, pool, label, specs, repeats, generation_base, input_base):
        rows = []
        self.status(
            phase="evaluation",
            arm=label,
            evaluation_completed=0,
            evaluation_planned=len(specs) * repeats,
        )
        for spec in specs:
            for repeat in range(repeats):
                _, row = self.rollout(
                    pool,
                    spec,
                    self.out / "evaluations" / label / f"episode-{len(rows):03d}",
                    generation_base + spec["variant"] * 10007 + repeat * 1009,
                    input_base + spec["variant"] * 10007 + repeat * 1009,
                )
                rows.append(row)
                write_json(self.out / "evaluations" / label / "episodes.json", rows)
                self.status(evaluation_completed=len(rows), last_reward=row["reward"])
        return rows

    def run(self):
        from .resident import TrainPool

        history = []
        checkpoints = []
        with TrainPool(self.cfg) as pool:
            base_train = self.evaluate(
                pool, "base-training-probe", train_specs(), 4, 2846121000, 2856121000
            )
            base_dev = self.evaluate(
                pool, "base-development", instances("development"), 2, 2866121000, 2876121000
            )
            for group in range(250):
                spec = train_specs()[group % 2]
                directory = self.out / "training" / f"group-{group:03d}"
                samples = []
                self.status(phase="rl_rollouts", group=group + 1, rollout_completed=0)
                for candidate in range(8):
                    sample, _ = self.rollout(
                        pool,
                        spec,
                        directory / f"episode-{candidate:02d}",
                        2806121000 + group * 10007 + candidate * 1009,
                        2816121000 + group * 1009,
                        collect=True,
                    )
                    samples.append(sample)
                    self.status(
                        rollout_completed=len(samples), training_rollouts=group * 8 + len(samples)
                    )
                write_json(
                    directory / "rollouts.json",
                    dict(
                        instance=spec,
                        group=group,
                        adapter=pool.adapter,
                        samples=samples,
                        complete=True,
                    ),
                )
                self.status(phase="rl_update")
                result = pool.learn_guarded(
                    [x["turns"][0] for x in samples],
                    rewards=[x["reward"] for x in samples],
                    output=str(directory / "update"),
                )
                write_json(directory / "update.json", result)
                history.append(
                    dict(
                        group=group + 1,
                        instance=spec,
                        rewards=[x["reward"] for x in samples],
                        result=result,
                        unchanged=sum(x["source"] == source(spec) for x in samples),
                    )
                )
                write_json(self.out / "training.json", history)
                self.status(
                    groups_completed=group + 1,
                    accepted_updates=sum(x["result"]["updates"] for x in history),
                    learning_rate=result["accepted_learning_rate"],
                    adapter=pool.adapter,
                )
                if group + 1 in CHECKPOINT_GROUPS:
                    count = (group + 1) * 8
                    fitted = self.evaluate(
                        pool,
                        f"rollouts-{count}-training-probe",
                        train_specs(),
                        4,
                        2846121000,
                        2856121000,
                    )
                    development = self.evaluate(
                        pool,
                        f"rollouts-{count}-development",
                        instances("development"),
                        2,
                        2866121000,
                        2876121000,
                    )
                    record = dict(
                        rollouts=count,
                        group=group + 1,
                        adapter=pool.adapter,
                        weights_sha256=file_hash(Path(pool.adapter) / "adapter_model.safetensors")
                        if pool.adapter
                        else None,
                        training_probe=compare_rows(base_train, fitted),
                        development=compare_rows(base_dev, development),
                    )
                    checkpoints.append(record)
                    write_json(self.out / "checkpoints.json", checkpoints)
            selected = select_checkpoint(checkpoints)
            # This handoff is the only input to the Jetson final job. Test episodes
            # have not been run, and the choice is immutable before transfer.
            write_json(self.out / "selected-checkpoint.json", selected)
            write_json(
                self.out / "handoff.json",
                dict(
                    version="long-rl-jetson-final-v1",
                    selected=selected,
                    training_manifest_sha256=file_hash(self.out / "manifest.json"),
                    code_hashes=self.manifest["code_hashes"],
                    base_files_digest=self.manifest["base_files_digest"],
                    evaluation=self.manifest["jetson_evaluation"],
                    training_rollouts=2000,
                    accepted_updates=self.state["accepted_updates"],
                    test_used_for_selection=False,
                ),
            )
            self.status(
                status="training_complete",
                phase="awaiting_jetson_final",
                selected_rollouts=selected["rollouts"],
            )
            write_json(
                self.out / "summary.json",
                dict(
                    status="training_complete",
                    selected=selected,
                    checkpoints=checkpoints,
                    training_rollouts=2000,
                    accepted_updates=self.state["accepted_updates"],
                    heldout_opened=False,
                    elapsed_seconds=time.monotonic() - self.started,
                ),
            )


def verify_preflight(cfg, path):
    smoke = read_json(path)
    checks = (
        "cold_resident_parity",
        "reset_parity",
        "checkpoint_reload_parity",
        "resident_restore_parity",
        "supervised_direction",
        "on_policy_rl_direction",
        "post_rl_reset_parity",
    )
    if smoke["configuration"] != cfg or not all(smoke.get(x) for x in checks):
        raise ValueError("Matched runtime/numerical preflight did not pass")
    for name, digest in smoke["source_files"].items():
        if file_hash(ROOT / name) != digest:
            raise ValueError("Runtime changed after preflight: " + name)


def main():
    parser = argparse.ArgumentParser()
    for name in ("config", "preflight", "t4-conformance", "jetson-conformance", "output"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if (
        cfg["group_size"] != 8
        or cfg["steps"] != 250
        or cfg["policy_compute_dtype"] != "float16"
        or cfg["repair_action_format"] != "short-patch-eval-v1"
        or cfg["cuda_arch"] != "7.5"
    ):
        raise ValueError("Configuration does not match the long-run protocol")
    verify_preflight(cfg, args.preflight)
    _, _, base_digest = verify_base(cfg)
    conformance = compare_conformance(
        read_json(args.t4_conformance), read_json(args.jetson_conformance)
    )
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    for name, collect in (
        ("config.json", True),
        ("training-config.json", True),
        ("evaluation-config.json", False),
    ):
        write_json(out / name, {**cfg, "collect_logprobs": collect})
    manifest = dict(
        version="t4-long-rl-v1",
        config=cfg,
        code_hashes=hashes(),
        base_files_digest=base_digest,
        training=train_specs(),
        development=instances("development"),
        final_test=instances("test"),
        training_rollouts=2000,
        groups=250,
        rollouts_per_group=8,
        epochs_per_group=2,
        checkpoint_rollouts=[x * 8 for x in CHECKPOINT_GROUPS],
        numerical_preflight_sha256=file_hash(args.preflight),
        conformance=conformance,
        t4_conformance_sha256=file_hash(args.t4_conformance),
        jetson_conformance_sha256=file_hash(args.jetson_conformance),
        policy="fresh base, no SFT warm start; all nonzero-variance groups learn from unchanged graded rewards",
        drift_guard="KL >0.02 rolls back weights and Adam, halves learning rate down to 0.000025 and retries; rejected attempts logged",
        stopping="2000 fresh rollouts regardless of flat probes or zero-variance groups; infrastructure/numerical errors abort",
        selection="highest mean T4 development reward among four checkpoints, ties select earliest; no training/final-test selection",
        jetson_evaluation=dict(
            development=instances("development"),
            development_repeats=2,
            development_generation_seed=2906121000,
            development_input_seed=2916121000,
            test=instances("test"),
            test_repeats=4,
            test_generation_seed=2926121000,
            test_input_seed=2936121000,
            policies=["base", "selected_rl"],
            checkpoint_frozen_before_evaluation=True,
        ),
        scope="Two training snippets and transfer within the frozen masked-row-argmax repair suite; not the public three-task Harbor benchmark",
    )
    write_json(out / "manifest.json", manifest)
    runner = LongRun(out, cfg, manifest)
    with Path(cfg["gpu_lock_path"]).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            runner.run()
        except BaseException as error:
            runner.status(status="failed", error=f"{type(error).__name__}: {error}")
            raise


if __name__ == "__main__":
    main()
