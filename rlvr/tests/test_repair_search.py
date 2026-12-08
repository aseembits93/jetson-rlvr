from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from rlvr.core import ROOT, read_json, write_json
from rlvr.repair.benchmark import digest
from rlvr.repair.difficulty import instances
from rlvr.repair.calibrate import GATE
from rlvr.repair.search import (
    QUALITY,
    prior_registry,
    quality_check,
    wait_for_predecessor,
    wait_for_search,
)
from rlvr.tests import test_repair_experiment as handoff_fixtures


class SearchQualityTests(unittest.TestCase):
    def test_fresh_checkout_qualifies_without_a_historical_predecessor(self):
        from rlvr.repair.search import run

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = read_json(ROOT / "rlvr/configs/jetson-repair.json")
            config["agent_image"] = "sha256:" + "a" * 64
            config["gpu_lock_path"] = str(root / "gpu.lock")
            write_json(root / "config.json", config)
            attempted = []

            def calibrate(command, **kwargs):
                self.assertIn("rlvr.repair.calibrate", command)
                current = read_json(command[command.index("--config") + 1])
                attempted.extend(current["tasks"])
                output = Path(command[command.index("--output") + 1])
                write_json(output / "summary.json", dict(selected_tasks=[], groups=[]))

            args = SimpleNamespace(
                config=root / "config.json",
                output=root / "qualification",
                prior_search=None,
                predecessor=None,
                target=3,
            )
            with (
                patch("rlvr.repair.search.runtime_versions", return_value={}),
                patch("rlvr.repair.search.subprocess.run", side_effect=calibrate),
            ):
                run(args)
            self.assertEqual(attempted, config["tasks"])
            state = read_json(args.output / "state.json")
            self.assertEqual(state["status"], "needs_more_candidates")
            self.assertIsNone(state["predecessor"])
            self.assertEqual(state["updates"], 0)
            self.assertEqual(len(read_json(args.output / "registry.json")), 3)

    def fixture(self, root):
        rows = []
        for spec in instances(("masked-row-argmax",)):
            for repeat, reward in enumerate((1.0, 0.5, 1.0, 0.25)):
                directory = root / f"{spec['id']}-{repeat}"
                candidate = f"// artifact {spec['id']}-{repeat}\n"
                write_json(directory / "sample.json", dict(source=candidate))
                write_json(
                    directory / "verifier.json",
                    dict(cases=[dict(passed=i < int(24 * reward)) for i in range(24)]),
                )
                rows.append(
                    dict(
                        instance=spec,
                        repeat=repeat,
                        generation_seed=100 + spec["variant"] * 4 + repeat,
                        input_seed=200 + spec["variant"],
                        reward=reward,
                        fully_correct=reward == 1,
                        policy_valid=True,
                        compiled=True,
                        edited=True,
                        turns=2,
                        episode=str(directory),
                        artifact_sha256=digest(candidate),
                    )
                )
        write_json(root / "episodes.json", rows)
        return dict(gpu_lock_path=str(root / "gpu.lock")), rows

    def grader(self, rows, unstable=False):
        scores = {row["artifact_sha256"]: row["reward"] for row in rows}

        def grade(config, candidate, spec, seed, output):
            artifact = digest(candidate)
            score = scores.get(artifact, 1.0)
            if unstable and Path(output).name == "00-replay.json":
                score = 0.5
            return dict(
                reward=score,
                fully_correct=score == 1,
                source_sha256=artifact,
                policy_valid=True,
                compiled=True,
                cases=[dict(passed=i < int(24 * score)) for i in range(24)],
                family_scores=dict.fromkeys(("small", "irregular", "values"), score),
            )

        return grade

    def test_instability_rejects_an_otherwise_qualifying_candidate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, rows = self.fixture(root)
            with patch("rlvr.repair.search.grade", self.grader(rows, unstable=True)):
                result = quality_check(config, root, "masked-row-argmax", root / "quality")
            self.assertFalse(result["passed"])
            self.assertIn("nonrepeatable_score:0", result["reasons"])
            self.assertEqual(len(result["evidence"]), 8)

    def test_equal_total_reward_cannot_hide_different_passing_cases(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, rows = self.fixture(root)
            original = self.grader(rows)

            def changed(config, candidate, spec, seed, output):
                report = original(config, candidate, spec, seed, output)
                if Path(output).name == "01-replay.json":
                    report["cases"].reverse()
                return report

            with patch("rlvr.repair.search.grade", changed):
                result = quality_check(config, root, "masked-row-argmax", root / "quality")
            self.assertFalse(result["passed"])
            self.assertIn("nonrepeatable_cases:1", result["reasons"])

    def test_infrastructure_error_never_becomes_candidate_rejection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, rows = self.fixture(root)
            with patch("rlvr.repair.search.grade", side_effect=RuntimeError("CUDA unavailable")):
                with self.assertRaisesRegex(RuntimeError, "CUDA unavailable"):
                    quality_check(config, root, "masked-row-argmax", root / "quality")
            self.assertFalse((root / "quality/summary.json").exists())

    def test_failed_predecessor_requires_inspection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_json(root / "previous/state.json", dict(status="failed", completed=3))
            with self.assertRaisesRegex(RuntimeError, "Predecessor is failed"):
                wait_for_predecessor(root / "previous", {}, root / "new")

    def previous_search(self, root):
        config, qualified = handoff_fixtures.EnvironmentHandoffTests().calibration_fixture(
            root / "calibration"
        )
        rejected = dict(
            task="segmented-scan",
            qualified=False,
            calibration_passed=False,
            quality_status="not_run",
            groups=[],
        )
        registry = [rejected, qualified]
        write_json(root / "config.json", config)
        write_json(
            root / "protocol.json",
            dict(config=config, runtime={"fixture": "cpu"}, gate=GATE, quality=QUALITY),
        )
        write_json(
            root / "state.json",
            dict(status="needs_more_candidates", target=5, qualified_candidates=1),
        )
        write_json(root / "registry.json", registry)
        write_json(
            root / "summary.json",
            dict(
                target=5,
                heldout_used=False,
                registry=registry,
                selected_tasks=["masked-row-argmax"],
            ),
        )
        return {**config, "tasks": ["row-prefix-max"]}, registry

    def test_continuation_preserves_rejections_and_revalidates_qualified_evidence(self):
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch("rlvr.repair.search.runtime_versions", return_value={"fixture": "cpu"}),
        ):
            root = Path(temporary)
            config, expected = self.previous_search(root)
            self.assertEqual(prior_registry(root, config, 5), expected)
            report = root / "calibration/quality/00-fresh.json"
            measured = read_json(report)
            measured["reward"] = 0
            write_json(report, measured)
            with self.assertRaisesRegex(ValueError, "reward differs"):
                prior_registry(root, config, 5)

    def test_continuation_rejects_changed_budgets_and_duplicate_tasks(self):
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch("rlvr.repair.search.runtime_versions", return_value={"fixture": "cpu"}),
        ):
            root = Path(temporary)
            config, _ = self.previous_search(root)
            with self.assertRaisesRegex(ValueError, "different target, policy"):
                prior_registry(root, {**config, "agent_step_limit": 8}, 5)
            with self.assertRaisesRegex(ValueError, "must not repeat"):
                prior_registry(root, {**config, "tasks": ["masked-row-argmax"]}, 5)
            with self.assertRaises(ValueError):
                prior_registry(root, config, 4)

    def test_failed_prior_search_never_starts_more_model_episodes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_json(root / "previous/state.json", dict(status="failed"))
            with self.assertRaisesRegex(RuntimeError, "Prior search is failed"):
                wait_for_search(root / "previous", {}, root / "next")


if __name__ == "__main__":
    unittest.main()
