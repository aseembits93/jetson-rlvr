import unittest
import tempfile
from pathlib import Path

from rlvr.core import (
    advantages,
    bounded_prompt,
    trajectory_weights,
)


from rlvr.repair.benchmark import read_source


class ProtocolTests(unittest.TestCase):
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

    def test_artifact_read_rejects_symlinks_and_preserves_source(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "submission.cu"
            source = "// unexecuted CUDA source\n\n"
            path.write_text(source)
            self.assertEqual(read_source(path), source)
            other = Path(temp) / "other.cu"
            other.symlink_to(path)
            with self.assertRaises(OSError):
                read_source(other)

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
