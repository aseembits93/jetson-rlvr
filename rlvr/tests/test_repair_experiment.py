import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rlvr.core import ROOT, load_config, read_json, write_json
from rlvr.repair.benchmark import VERSION, FAMILIES, cases, digest, partial_control_source, source
from rlvr.repair.calibrate import GATE
from rlvr.repair.difficulty import instances
from rlvr.repair.environments import SUITE
from rlvr.repair.experiment import (
    development_ready,
    schedule,
    select_qualified,
    verify_qualification,
    wait_for_qualified,
)
from rlvr.repair.provenance import verify_episode
from rlvr.repair.search import QUALITY
from rlvr.worker import update


def trajectory_fixture(config, seed, adapter=None):
    sample = dict(
        turns=[dict(seed=seed, prompt_ids=[1, 2], completion_ids=[3], old_logps=[-0.5])],
        exit_status="Submitted",
    )
    trajectory = dict(
        info=dict(
            mini_version=config["mini_swe_agent_version"],
            exit_status="Submitted",
            config=dict(
                model=dict(
                    model_name=config["model"],
                    revision=config["revision"],
                    adapter=adapter,
                    model_class="rlvr.mini_rollout.LocalQLoRAModel",
                    temperature=config["temperature"],
                ),
                agent_type="minisweagent.agents.default.DefaultAgent",
                environment_type="rlvr.mini_rollout.EpisodeEnvironment",
                agent=dict(
                    step_limit=config["agent_step_limit"],
                    wall_time_limit_seconds=config["agent_wall_time_seconds"],
                ),
                environment=dict(
                    image=config["agent_image"], timeout=config["agent_command_timeout_seconds"]
                ),
            ),
        )
    )
    return sample, trajectory


class EnvironmentHandoffTests(unittest.TestCase):
    def test_unfinished_search_and_calibration_configs_cannot_train(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_json(root / "state.json", dict(status="running"))
            with self.assertRaisesRegex(ValueError, "has not reached"):
                select_qualified(root)
        with self.assertRaisesRegex(ValueError, "cannot perform optimizer updates"):
            update(None, {"calibration_only": True})

    def test_waiting_handoff_only_accepts_the_complete_declared_candidate_target(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            state = dict(
                status="running", target=5, qualified_candidates=2, phase="base_calibration"
            )
            write_json(root / "search/state.json", state)

            def finish(_):
                write_json(
                    root / "search/state.json",
                    {**state, "status": "candidate_target_reached", "qualified_candidates": 5},
                )

            with (
                patch("rlvr.repair.experiment.time.sleep", side_effect=finish),
                patch("builtins.print"),
            ):
                wait_for_qualified(root / "search", 5, root / "experiment.handoff.json")
            result = read_json(root / "experiment.handoff.json")
            self.assertEqual(result["status"], "ready_for_evidence_audit")
            self.assertFalse(result["training_started"])
            self.assertFalse((root / "experiment").exists())
            for status, count in [
                ("needs_more_candidates", 2),
                ("failed", 2),
                ("candidate_target_reached", 4),
            ]:
                write_json(
                    root / "search/state.json",
                    {**state, "status": status, "qualified_candidates": count},
                )
                with self.assertRaises(ValueError):
                    wait_for_qualified(root / "search", 5, root / "experiment.handoff.json")

    def test_config_requires_explicit_environment_protocol(self):
        config = read_json(ROOT / "rlvr/configs/jetson-repair.json")
        config.pop("calibration_only")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.json"
            write_json(path, config)
            with self.assertRaises(ValueError):
                load_config(path)
            config["environment_suite"] = SUITE
            write_json(path, config)
            self.assertEqual(load_config(path)["environment_suite"], SUITE)
            config["calibration_only"] = True
            write_json(path, config)
            with self.assertRaises(ValueError):
                load_config(path)

    def test_smaller_scope_requires_explicit_choice_and_keeps_all_qualified_tasks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, record = self.calibration_fixture(root / "calibration")
            state = dict(status="needs_more_candidates", target=5, qualified_candidates=1)
            summary = dict(selected_tasks=[record["task"]], target=5, heldout_used=False)
            write_json(root / "state.json", state)
            write_json(root / "summary.json", summary)
            write_json(
                root / "registry.json", [record, dict(task="rejected-task", qualified=False)]
            )
            write_json(root / "config.json", config)
            write_json(root / "protocol.json", dict(config=config, runtime={"test": "runtime"}))
            with self.assertRaises(ValueError):
                select_qualified(root, 1)
            with patch("rlvr.repair.experiment.runtime_versions", return_value={"test": "runtime"}):
                _, tasks, evidence = select_qualified(root, 1, accept_smaller_search=True)
                self.assertEqual(tasks, [record["task"]])
                self.assertEqual(len(evidence[0]["evidence_files"]), 44)
                self.assertEqual(read_json(root / "state.json"), state)
                self.assertEqual(read_json(root / "summary.json"), summary)
                for changed in [
                    dict(status="running"),
                    dict(status="failed"),
                    dict(status="candidate_target_reached"),
                    dict(target=1),
                    dict(qualified_candidates=2),
                ]:
                    write_json(root / "state.json", {**state, **changed})
                    with self.assertRaises(ValueError):
                        select_qualified(root, 1, accept_smaller_search=True)
                write_json(root / "state.json", state)
                write_json(root / "summary.json", {**summary, "heldout_used": True})
                with self.assertRaises(ValueError):
                    select_qualified(root, 1, accept_smaller_search=True)
                write_json(root / "summary.json", summary)
                report_path = root / "calibration/quality/00-fresh.json"
                report = read_json(report_path)
                report["reward"] = 0
                write_json(report_path, report)
                with self.assertRaisesRegex(ValueError, "reward differs"):
                    select_qualified(root, 1, accept_smaller_search=True)

    def test_three_environment_plan_preserves_per_environment_budget_and_pairs(self):
        tasks = ["masked-row-argmax", "row-prefix-max", "masked-cumsum"]
        plan = schedule(tasks)
        self.assertEqual(len(plan["training_groups"]), 36)
        self.assertEqual(sum(len(g["generation_seeds"]) for g in plan["training_groups"]), 144)
        self.assertEqual(len(plan["development_entries"]), 24)
        self.assertEqual(len(plan["evaluation_entries"]), 144)
        for task in tasks:
            groups = [g for g in plan["training_groups"] if g["instance"]["task"] == task]
            self.assertEqual(len(groups), 12)
            self.assertEqual({g["instance"]["variant"] for g in groups}, set(range(8)))
        for split in ("development_entries", "evaluation_entries"):
            entries = plan[split]
            for index in range(0, len(entries), 2):
                a, b = entries[index : index + 2]
                self.assertEqual({a["policy"], b["policy"]}, {"base", "rl"})
                self.assertEqual(
                    {k: v for k, v in a.items() if k != "policy"},
                    {k: v for k, v in b.items() if k != "policy"},
                )

    def test_declared_environment_plan_has_equal_budgets_and_disjoint_seed_domains(self):
        tasks = ["masked-row-argmax", "row-prefix-max", "masked-cumsum"]
        plan = schedule(tasks)
        self.assertEqual(len(plan["training_groups"]), 36)
        self.assertEqual(len(plan["development_entries"]), 24)
        self.assertEqual(len(plan["evaluation_entries"]), 144)
        used = set()
        domains = [
            [g["input_seed"] for g in plan["training_groups"]],
            [s for g in plan["training_groups"] for s in g["generation_seeds"]],
        ]
        for split in ("development_entries", "evaluation_entries"):
            pairs = {}
            for entry in plan[split]:
                key = (entry["instance"]["id"], entry["repeat"])
                pairs.setdefault(key, []).append(entry)
            for pair in pairs.values():
                self.assertEqual({e["policy"] for e in pair}, {"base", "rl"})
                self.assertEqual(len({e["input_seed"] for e in pair}), 1)
                self.assertEqual(len({e["generation_seed"] for e in pair}), 1)
            domains.extend(
                [
                    [p[0][field] for p in pairs.values()]
                    for field in ("input_seed", "generation_seed")
                ]
            )
        for domain in domains:
            self.assertEqual(len(domain), len(set(domain)))
            self.assertFalse(set(domain) & used)
            used.update(domain)
        self.assertEqual(
            {
                task: sum(g["instance"]["task"] == task for g in plan["training_groups"])
                for task in tasks
            },
            dict.fromkeys(tasks, 12),
        )
        first = plan["training_groups"][: len(tasks)]
        self.assertEqual({g["instance"]["task"] for g in first}, set(tasks))
        self.assertTrue(all(len(g["instance"]["faults"]) == 2 for g in first))
        for task in tasks:
            self.assertEqual(
                {
                    g["instance"]["variant"]
                    for g in plan["training_groups"]
                    if g["instance"]["task"] == task
                },
                set(range(8)),
            )

    def test_episode_provenance_rejects_adapter_budget_and_seed_mismatches(self):
        config = read_json(ROOT / "rlvr/configs/jetson-repair.json")
        sample, trajectory = trajectory_fixture(config, 123)
        self.assertTrue(verify_episode(sample, trajectory, config, 123, None))
        altered = copy.deepcopy(trajectory)
        altered["info"]["config"]["model"]["adapter"] = "/wrong-adapter"
        with self.assertRaises(ValueError):
            verify_episode(sample, altered, config, 123, None)
        altered = copy.deepcopy(trajectory)
        altered["info"]["config"]["agent"]["step_limit"] += 1
        with self.assertRaises(ValueError):
            verify_episode(sample, altered, config, 123, None)
        with self.assertRaises(ValueError):
            verify_episode(sample, trajectory, config, 124, None)
        altered_sample = copy.deepcopy(sample)
        altered_sample["turns"][0]["completion_ids"] *= config["max_new_tokens"] + 1
        with self.assertRaises(ValueError):
            verify_episode(altered_sample, trajectory, config, 123, None)
        empty = {**sample, "turns": []}
        with self.assertRaisesRegex(ValueError, "recorded budget timeout"):
            verify_episode(empty, trajectory, config, 123, None)
        empty["exit_status"] = trajectory["info"]["exit_status"] = "TimeExceeded"
        self.assertTrue(verify_episode(empty, trajectory, config, 123, None))

    def test_development_gate_preserves_holdout_for_training_revision(self):
        self.assertTrue(
            development_ready(
                {
                    "primary": {
                        "difference": 0.1,
                        "tasks": {"a": {"difference": 0.2}, "b": {"difference": 0}},
                    }
                }
            )
        )
        self.assertFalse(
            development_ready(
                {"primary": {"difference": 0.01, "tasks": {"a": {"difference": 0.01}}}}
            )
        )
        self.assertFalse(
            development_ready(
                {
                    "primary": {
                        "difference": 0.1,
                        "tasks": {"a": {"difference": 0.4}, "b": {"difference": -0.2}},
                    }
                }
            )
        )

    def calibration_fixture(self, root):
        config = read_json(ROOT / "rlvr/configs/jetson-repair.json")
        config["tasks"] = ["masked-row-argmax"]
        specs = instances(config["tasks"], language_version=config["language_version"])
        write_json(root / "config.json", config)
        write_json(
            root / "protocol.json",
            dict(
                config=config,
                gate=GATE,
                instances=specs,
                source_hashes={s["id"]: digest(source(s)) for s in specs},
            ),
        )
        rows, evidence = [], []

        def report(candidate, spec, seed, correct):
            ledger = [
                dict(id=c["id"], family=c["family"], passed=correct or c["rows"] == 1)
                for c in cases(spec["task"], seed)
            ]
            scores = {f: sum(c["passed"] for c in ledger if c["family"] == f) / 8 for f in FAMILIES}
            return dict(
                version=VERSION,
                instance=spec,
                seed=seed,
                source_sha256=digest(candidate),
                policy_valid=True,
                compiled=True,
                cases=ledger,
                family_scores=scores,
                fully_correct=correct,
                reward=sum(scores.values()) / 3,
            )

        for spec in specs:
            for repeat in range(4):
                correct = repeat % 2 == 0
                candidate = source(spec, True) if correct else partial_control_source(spec)
                seed = config["calibration_seed_offset"] + 82000000 + spec["variant"] * 1009
                generation = (
                    config["calibration_seed_offset"]
                    + 92000000
                    + spec["variant"] * 10007
                    + repeat * 1009
                )
                episode = root / spec["id"] / f"episode-{repeat:02d}"
                sample, trajectory = trajectory_fixture(config, generation)
                sample["source"] = candidate
                write_json(episode / "sample.json", sample)
                write_json(episode / "trajectory.json", trajectory)
                original = report(candidate, spec, seed, correct)
                write_json(episode / "verifier.json", original)
                row = dict(
                    instance=spec,
                    repeat=repeat,
                    input_seed=seed,
                    generation_seed=generation,
                    reward=original["reward"],
                    fully_correct=correct,
                    policy_valid=True,
                    compiled=True,
                    edited=True,
                    turns=1,
                    episode=str(episode),
                    artifact_sha256=digest(candidate),
                )
                rows.append(row)
                item = dict(instance=spec, repeat=repeat)
                for label, value in [
                    ("replay", seed),
                    ("fresh", seed + QUALITY["fresh_input_seed_offset"]),
                ]:
                    path = root / "quality" / f"{len(rows) - 1:02d}-{label}.json"
                    measured = report(candidate, spec, value, correct)
                    write_json(path, measured)
                    item[label] = dict(report=str(path), reward=measured["reward"])
                evidence.append(item)
        write_json(root / "episodes.json", rows)
        write_json(
            root / "quality/summary.json",
            dict(passed=True, reasons=[], heldout_used=False, evidence=evidence),
        )
        record = dict(
            task="masked-row-argmax",
            qualified=True,
            calibration_passed=True,
            quality_status="pass",
            calibration=str(root),
            quality_report=str(root / "quality/summary.json"),
        )
        return config, record

    def test_qualification_checks_actual_ledgers_instead_of_trusting_success_flags(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, record = self.calibration_fixture(root)
            result = verify_qualification(record, config)
            self.assertEqual(result["task"], "masked-row-argmax")
            self.assertTrue(result["evidence_files"])
            path = root / "quality/00-replay.json"
            report = read_json(path)
            report["reward"] = 0  # Keep the superficially successful summary unchanged.
            write_json(path, report)
            with self.assertRaisesRegex(ValueError, "reward differs"):
                verify_qualification(record, config)


if __name__ == "__main__":
    unittest.main()
