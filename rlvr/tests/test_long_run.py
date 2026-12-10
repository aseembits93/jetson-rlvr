import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from rlvr.frozen_base import verify, files_digest
from rlvr.learning.conformance import fixtures, compare
from rlvr.learning.long_run import CHECKPOINT_GROUPS, select_checkpoint, train_specs
from rlvr.learning.short_patch import prompt
from rlvr.learning.tasks import instances
from rlvr.repair.benchmark import digest, policy


class LongProtocolTests(unittest.TestCase):
    def test_portable_weights_verify_bytes_and_origin_independent_of_runtime(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            origin = dict(model="pinned", revision="abc", torch="origin-runtime")
            for name in (
                "model.safetensors",
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
            ):
                (root / name).write_text("fixture-" + name)
            (root / "rlvr-base.json").write_text(json.dumps(origin))
            files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()}
            cfg = dict(
                model="pinned",
                revision="abc",
                frozen_base_cache=str(root),
                frozen_base_files=files,
                expected_base_identity=origin,
                expected_runtime_identity={"torch": "different-device-runtime"},
            )
            self.assertEqual(verify(cfg), (root.resolve(), origin, files_digest(files)))
            (root / "model.safetensors").write_text("changed")
            with self.assertRaises(ValueError):
                verify(cfg)

    def test_frozen_manifest_rejects_incomplete_files_and_path_traversal(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = dict(frozen_base_cache=temp, frozen_base_files={})
            with self.assertRaises(ValueError):
                verify(cfg)

    def test_duration_budget_and_development_only_checkpoint_selection(self):
        self.assertEqual([g * 8 for g in CHECKPOINT_GROUPS], [200, 504, 1000, 2000])
        self.assertEqual([x["variant"] for x in train_specs()], [3, 6])
        rows = [
            dict(rollouts=200, development={"rl": 0.4}, training_probe={"rl": 1.0}),
            dict(rollouts=504, development={"rl": 0.5}, training_probe={"rl": 0.3}),
            dict(rollouts=1000, development={"rl": 0.5}, training_probe={"rl": 0.9}),
        ]
        self.assertIs(select_checkpoint(rows), rows[1])

    def test_training_prompt_identical_and_evaluation_requires_explicit_mode(self):
        for spec in train_specs():
            self.assertEqual(prompt(spec), prompt(spec, allow_evaluation=True))
        for split in ("development", "test"):
            spec = instances(split)[0]
            with self.assertRaises(ValueError):
                prompt(spec)
            self.assertEqual(len(prompt(spec, allow_evaluation=True)), 2)

    def test_conformance_covers_both_failure_classes_and_rejects_missing_device(self):
        items = fixtures()
        self.assertEqual(len(items), 24)
        for item in items:
            self.assertEqual(
                policy(item["candidate"], item["instance"])[0], item["kind"] != "policy-error"
            )
        with self.assertRaises(ValueError):
            compare(
                dict(passed=True, cuda_arch="7.5", records=[]),
                dict(passed=True, cuda_arch="8.7", records=[]),
            )
        rows = [
            dict(
                id=x["id"],
                instance=x["instance"],
                seed=x["seed"],
                source_sha256=digest(x["candidate"]),
                case_deck_sha256="same-deck",
                policy_valid=True,
                compiled=True,
                reward=1.0,
                family_scores={"small": 1.0, "irregular": 1.0, "values": 1.0},
                case_passes=[True] * 24,
            )
            for x in items
        ]
        a = dict(passed=True, cuda_arch="7.5", records=rows)
        b = dict(passed=True, cuda_arch="8.7", records=copy.deepcopy(rows))
        self.assertTrue(compare(a, b)["passed"])
        b["records"][0]["case_deck_sha256"] = "different-inputs"
        with self.assertRaises(ValueError):
            compare(a, b)
        with self.assertRaises(ValueError):
            compare(a, a)


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("minisweagent"),
    "requires runtime dependencies",
)
class GuardRollbackTests(unittest.TestCase):
    def make_engine(self):
        import torch
        from rlvr.learning.resident import Engine

        engine = object.__new__(Engine)
        engine.torch = torch
        p = torch.nn.Parameter(torch.tensor([1.0]))
        engine.parameters = [p]
        engine.optimizer = torch.optim.AdamW([p], lr=0.0002, weight_decay=0.0)
        p.grad = torch.tensor([0.25])
        engine.optimizer.step()
        engine.optimizer.zero_grad()
        engine.scaler = torch.amp.GradScaler("cpu", enabled=False)
        engine.model = SimpleNamespace(eval=lambda: None, config=SimpleNamespace(use_cache=True))
        engine.updates = 7
        engine.adapter = "actor"
        return engine, p

    def test_rejected_attempt_restores_adam_and_actor_before_retry(self):
        import torch

        engine, p = self.make_engine()
        initial = p.detach().clone()
        step = engine.optimizer.state[p]["step"].clone()
        moment = engine.optimizer.state[p]["exp_avg"].clone()
        calls = []

        def fake(turns, **kwargs):
            self.assertEqual(kwargs["expected_adapter"], engine.adapter)
            torch.testing.assert_close(p, initial, rtol=0, atol=0)
            torch.testing.assert_close(engine.optimizer.state[p]["exp_avg"], moment, rtol=0, atol=0)
            calls.append(engine.optimizer.param_groups[0]["lr"])
            p.grad = torch.tensor([0.5])
            engine.optimizer.step()
            engine.updates += 2
            engine.adapter = kwargs["output"]
            return dict(
                adapter=engine.adapter,
                updates=2,
                metadata={"stopped": "policy_drift_limit" if len(calls) == 1 else None},
            )

        engine.learn = fake
        result = engine.learn_guarded(
            [{}], rewards=[1.0], output="/unused", expected_adapter="actor"
        )
        self.assertEqual(calls, [0.0002, 0.0001])
        self.assertEqual(result["updates"], 2)
        self.assertEqual(engine.updates, 9)
        torch.testing.assert_close(engine.optimizer.state[p]["step"], step + 1, rtol=0, atol=0)

    def test_all_rejected_attempts_leave_original_policy_and_moments(self):
        import torch

        engine, p = self.make_engine()
        initial = p.detach().clone()
        moment = engine.optimizer.state[p]["exp_avg"].clone()

        def fake(turns, **kwargs):
            p.grad = torch.tensor([0.5])
            engine.optimizer.step()
            engine.updates += 2
            engine.adapter = kwargs["output"]
            return dict(
                adapter=engine.adapter, updates=2, metadata={"stopped": "policy_drift_limit"}
            )

        engine.learn = fake
        result = engine.learn_guarded(
            [{}], rewards=[1.0], output="/unused", expected_adapter="actor"
        )
        self.assertEqual(result["updates"], 0)
        self.assertEqual(len(result["attempts"]), 4)
        self.assertEqual(engine.adapter, "actor")
        self.assertEqual(engine.updates, 7)
        self.assertEqual(engine.optimizer.param_groups[0]["lr"], 0.000025)
        torch.testing.assert_close(p, initial, rtol=0, atol=0)
        torch.testing.assert_close(engine.optimizer.state[p]["exp_avg"], moment, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
