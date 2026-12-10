"""Published claims must be recoverable from complete, paired episode records."""

import json
from pathlib import Path
import shutil
import tempfile
import unittest

from rlvr.core import ROOT
from rlvr.learning.report import check


class PublishedResultsTests(unittest.TestCase):
    def test_all_episodes_reproduce_the_reported_results(self):
        results, windows = check(ROOT / "experiments/duration/results")
        self.assertEqual(results["test"]["pairs"], 64)
        self.assertEqual(results["test"]["fully_correct_rl"], 0)
        self.assertEqual(results["test"]["difference"], 0.125)
        self.assertEqual(len(windows), 10)

    def test_changed_seed_cannot_remain_a_paired_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "results"
            shutil.copytree(ROOT / "experiments/duration/results", directory)
            path = directory / "selected_rl-test.json"
            rows = json.loads(path.read_text())
            rows[0]["generation_seed"] += 1
            path.write_text(json.dumps(rows))
            with self.assertRaises(ValueError):
                check(directory)
