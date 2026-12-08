"""Docker image startup banners must never contaminate protected JSON reports."""

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from rlvr.repair.environments import instances
from rlvr.repair.grade import grade


class RepairGradeRuntimeTests(unittest.TestCase):
    def test_report_reader_bypasses_vendor_entrypoint(self):
        def docker(command, **kwargs):
            output = "CUDA image startup banner\n"
            if "/logs/result.json" in command:
                # Docker runs the image's banner-producing entrypoint unless
                # the invocation explicitly selects the report reader.
                if (
                    "--entrypoint" in command
                    and command[command.index("--entrypoint") + 1] == "/bin/cat"
                ):
                    output = ""
                output += '{"reward": 0.5}'
            return SimpleNamespace(returncode=0, stdout=output, stderr="")

        spec = instances("train", ("masked-row-argmax",))[0]
        with tempfile.TemporaryDirectory() as temporary:
            with (
                patch("rlvr.repair.grade.subprocess.run", side_effect=docker),
                patch("rlvr.repair.grade.validate_report") as validate,
            ):
                report = grade(
                    {"agent_image": "fixture"},
                    "fixture",
                    spec,
                    42,
                    Path(temporary) / "report.json",
                )
            self.assertEqual(report, {"reward": 0.5})
            validate.assert_called_once_with(report, "fixture", spec, 42)


if __name__ == "__main__":
    unittest.main()
