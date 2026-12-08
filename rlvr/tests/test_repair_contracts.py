"""Released task semantics and the standalone protected verifier package."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from rlvr.core import ROOT, load_config
from rlvr.repair import difficulty, environments
from rlvr.repair.grade import stage_tests


class ReleasedContractsTests(unittest.TestCase):
    def test_default_config_and_splits_include_exactly_the_three_contracts(self):
        tasks = ("masked-row-argmax", "row-prefix-max", "masked-cumsum")
        config = load_config(ROOT / "rlvr/configs/jetson-repair.json")
        self.assertEqual(tuple(config["tasks"]), tasks)
        self.assertEqual(difficulty.TASKS, tasks)
        self.assertEqual(set(environments.FAULTS), set(tasks))
        self.assertTrue(config["calibration_only"])

    def test_edge_semantics(self):
        oracle = difficulty.oracle
        self.assertEqual(
            oracle("masked-row-argmax", 2, 3, [-4, -2, -2, 8, 7, 6], [1, 1, 1, 0, 0, 0]), [1, -1]
        )
        self.assertEqual(
            oracle("row-prefix-max", 2, 3, [-4, -7, -2, -9, -3, -5], [0] * 6),
            [-4, -4, -2, -9, -3, -3],
        )
        self.assertEqual(
            oracle("masked-cumsum", 2, 3, [2, -3, 5, -1, 4, 8], [1, 0, 1, 0, 1, 0]),
            [2, 2, 7, 0, 4, 4],
        )

    def test_staged_verifier_has_every_contract_without_the_host_repository(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "tests"
            spec = environments.instances("train", ("masked-cumsum",))[0]
            stage_tests(root, spec)
            script = (
                "import sys; sys.path.insert(0,sys.argv[1]); "
                "from rlvr.repair.benchmark import source, cases; "
                "from rlvr.repair.environments import instances; "
                "from rlvr.repair.difficulty import TASKS; "
                "assert len(TASKS)==3; "
                "assert all(len(cases(t,42))==24 and "
                "'__global__' in source(instances('train',(t,))[0]) for t in TASKS)"
            )
            subprocess.run(
                [sys.executable, "-I", "-c", script, str(root)],
                cwd=temporary,
                check=True,
                capture_output=True,
                text=True,
            )


if __name__ == "__main__":
    unittest.main()
