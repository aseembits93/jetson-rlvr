import unittest
import tempfile
from pathlib import Path

from rlvr.core import (
    advantages,
    bounded_prompt,
    collect_submission,
    messages,
    source_hash,
    trajectory_weights,
    validate_report,
)


class ProtocolTests(unittest.TestCase):
    def test_artifact_validation_never_executes_code(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "submission.py"
            source = 'raise RuntimeError("must not execute")\ndef topk(x,k): pass\n'
            path.write_text(source)
            self.assertEqual(collect_submission(path, "deepselect-topk"), source)
            path.write_text("def wrong(): pass")
            with self.assertRaises(ValueError):
                collect_submission(path, "deepselect-topk")
            path.write_text("def topk(")
            with self.assertRaises(SyntaxError):
                collect_submission(path, "deepselect-topk")

    def test_zero_variance_has_no_learning_signal(self):
        self.assertEqual(advantages([0, 0, 0, 0]), [0.0] * 4)
        self.assertEqual(advantages([1, 1, 1, 1]), [0.0] * 4)

    def test_advantages_are_group_relative(self):
        values = advantages([0, 0, 1, 1])
        self.assertAlmostEqual(sum(values), 0)
        self.assertLess(values[0], 0)
        self.assertGreater(values[-1], 0)
        self.assertAlmostEqual(sum(x * x for x in values) / 4, 1, places=3)
        with self.assertRaises(ValueError):
            advantages([0, 1.1])

    def test_report_requires_exact_source_full_deck_policy_and_speed(self):
        source = "def topk(x,k): pass\n"
        report = dict(
            source_sha256=source_hash(source),
            profile="full",
            reward=1,
            status="passed",
            correctness=dict(passed=196, total=196),
            submission_policy=dict(status="passed"),
            performance_gate=dict(passed=True),
        )
        self.assertEqual(validate_report(report, source, "deepselect-topk"), 1)
        for key, value in [
            ("profile", "smoke"),
            ("source_sha256", "stale"),
            ("correctness", {"passed": 2, "total": 2}),
            ("submission_policy", {"status": "exempt"}),
            ("performance_gate", {"passed": False}),
        ]:
            broken = {**report, key: value}
            with self.assertRaises(ValueError, msg=key):
                validate_report(broken, source, "deepselect-topk")
        with self.assertRaises(ValueError):
            validate_report(report, source, "opencv-contours")

    def test_valid_candidate_failure_is_zero(self):
        source = "def topk(x,k): pass\n"
        report = dict(source_sha256=source_hash(source), profile="full", reward=0, status="failed")
        self.assertEqual(validate_report(report, source, "deepselect-topk"), 0)

    def test_prompts_include_full_contract(self):
        from rlvr.core import ROOT

        for task in ("deepselect-topk", "opencv-contours"):
            prompt = messages(task)
            self.assertEqual(
                prompt[1]["content"], (ROOT / "tasks" / task / "instruction.md").read_text()
            )
            self.assertNotIn("solution/", prompt[0]["content"])
            ready = messages(task, {"system_prompt_version": "cuda-ready-v2"})
            self.assertEqual(ready[1], prompt[1])
            self.assertIn("already ready", ready[0]["content"])
            self.assertNotEqual(ready[0], prompt[0])

    def test_artifact_read_rejects_symlinks_and_preserves_source(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "submission.py"
            source = "def topk(x,k): pass\n\n"
            path.write_text(source)
            self.assertEqual(collect_submission(path, "deepselect-topk"), source)
            other = Path(temp) / "other.py"
            other.symlink_to(path)
            with self.assertRaises(OSError):
                collect_submission(other, "deepselect-topk")

    def test_context_preserves_contract_and_whole_exchanges(self):
        class Tokenizer:
            def apply_chat_template(self, values, **kwargs):
                self.last = values
                return list(range(sum(len(v["content"]) for v in values)))

        tokenizer = Tokenizer()
        history = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "complete contract"},
            {"role": "assistant", "content": "old action" * 30},
            {"role": "user", "content": "old observation"},
            {"role": "assistant", "content": "recent action"},
            {"role": "user", "content": "recent observation"},
        ]
        prompt, dropped = bounded_prompt(tokenizer, history, 200)
        self.assertEqual(dropped, 1)
        self.assertLessEqual(len(prompt), 200)
        self.assertTrue(tokenizer.last[1]["content"].startswith("complete contract"))
        self.assertEqual(tokenizer.last[2:], history[4:])
        with self.assertRaises(ValueError):
            bounded_prompt(tokenizer, history, 10)

    def test_turn_weighting_is_equal_per_assistant_token(self):
        turns = [{"completion_ids": [1, 2]}, {"completion_ids": [3] * 6}]
        self.assertEqual(trajectory_weights(turns), [0.25, 0.75])
        with self.assertRaises(ValueError):
            trajectory_weights([])


if __name__ == "__main__":
    unittest.main()
