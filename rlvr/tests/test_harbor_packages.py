"""Published Harbor packages must work independently of the source checkout."""

import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from rlvr.core import ROOT, read_json
from rlvr.repair.benchmark import instruction, policy, source
from rlvr.repair.difficulty import TASKS
from rlvr.repair.packages import SMOKE_SEED, check, export_task, package_files


class HarborPackageTests(unittest.TestCase):
    def test_published_packages_match_generators_and_replace_the_old_catalog(self):
        check(ROOT / "tasks")

    def test_complete_starters_and_oracle_are_separate_from_verifier(self):
        for task in TASKS:
            root = ROOT / "tasks" / task
            spec = read_json(root / "instance.json")
            self.assertEqual(spec, read_json(root / "tests/instance.json"))
            self.assertEqual(spec["split"], "train")
            self.assertEqual(spec["faults"], [0, 1])
            self.assertEqual((root / "instruction.md").read_text(), instruction(spec))
            app = root / "environment/app"
            self.assertEqual(
                {p.name for p in app.iterdir()},
                {"submission.cu", "check.py", "apply_kernel.py", "instruction.md"},
            )
            self.assertEqual((app / "submission.cu").read_text(), source(spec))
            oracle = (root / "solution/submission.cu").read_text()
            self.assertEqual(oracle, source(spec, True))
            self.assertTrue(policy(oracle, spec)[0])
            self.assertNotEqual(oracle, source(spec))
            docker = (root / "environment/Dockerfile").read_text()
            self.assertIn("COPY app/ /app/", docker)
            self.assertNotIn("tests", docker)
            self.assertNotIn("solution", docker)
            for script in (root / "tests/test.sh", root / "solution/solve.sh"):
                self.assertTrue(script.stat().st_mode & 0o111)
                subprocess.run(["bash", "-n", str(script)], check=True)

    def test_export_is_self_contained_and_never_overwrites_an_existing_task(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = export_task(Path(temporary) / "masked-cumsum", "masked-cumsum")
            original = package_files(root)
            with self.assertRaises(FileExistsError):
                export_task(root, "masked-cumsum")
            self.assertEqual(package_files(root), original)
            script = (
                "import sys; sys.path.insert(0,sys.argv[1]); "
                "from rlvr.repair.verifier import grade; "
                "from rlvr.repair.benchmark import cases; "
                "assert len(cases('masked-cumsum',42))==24"
            )
            subprocess.run(
                [sys.executable, "-I", "-c", script, str(root / "tests")],
                cwd=temporary,
                check=True,
                capture_output=True,
                text=True,
            )

    @unittest.skipUnless(importlib.util.find_spec("harbor"), "requires Harbor Python 3.12")
    def test_harbor_loads_all_three_packages_with_separate_verifiers(self):
        from harbor.models.task.task import Task

        for name in TASKS:
            task = Task(ROOT / "tasks" / name)
            self.assertEqual(task.config.verifier.user, "root")
            self.assertEqual(task.config.verifier.environment_mode.value, "separate")
            self.assertEqual(task.config.verifier.env["RLVR_EVALUATION_SEED"], str(SMOKE_SEED))
            self.assertEqual(task.config.artifacts, ["/app/submission.cu"])
            self.assertIsNone(task.config.environment.docker_image)


if __name__ == "__main__":
    unittest.main()
