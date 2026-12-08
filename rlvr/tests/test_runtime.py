"""Portable release config: pin images, preserve venv selection and existing files."""

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from rlvr.configure import prepare
from rlvr.core import ROOT, read_json
from rlvr.runtime import harbor_python, policy_python, require_frozen_image


class RuntimeConfigurationTests(unittest.TestCase):
    def test_pins_local_image_without_modifying_template(self):
        template = ROOT / "rlvr/configs/jetson-repair.json"
        original = template.read_bytes()
        image = "sha256:" + "a" * 64
        with (
            tempfile.TemporaryDirectory() as temp,
            patch("rlvr.configure.subprocess.check_output", return_value=image + "\n") as inspect,
        ):
            output = Path(temp) / "prepared.json"
            config = prepare(
                template,
                output,
                policy_interpreter=sys.executable,
                harbor_interpreter=str(Path(temp) / "harbor/bin/python"),
            )
            self.assertEqual(config, read_json(output))
            self.assertEqual(config["agent_image"], image)
            self.assertEqual(config["policy_python"], str(Path(sys.executable).absolute()))
            self.assertEqual(template.read_bytes(), original)
            self.assertEqual(
                inspect.call_args.args[0][:4], ["docker", "image", "inspect", "rlvr-grader:jetson"]
            )
            with self.assertRaises(FileExistsError):
                prepare(template, output)
            self.assertEqual(inspect.call_count, 1)

    def test_rejects_unpinned_images_without_writing_a_config(self):
        with self.assertRaises(ValueError):
            require_frozen_image({"agent_image": "rlvr-grader:jetson"})
        with (
            tempfile.TemporaryDirectory() as temp,
            patch("rlvr.configure.subprocess.check_output", return_value="not-an-image\n"),
        ):
            output = Path(temp) / "bad.json"
            with self.assertRaises(ValueError):
                prepare(ROOT / "rlvr/configs/jetson-repair.json", output)
            self.assertFalse(output.exists())

    def test_keeps_virtual_environment_interpreter_symlink(self):
        with tempfile.TemporaryDirectory() as temp:
            interpreter = Path(temp) / "venv/bin/python"
            interpreter.parent.mkdir(parents=True)
            interpreter.symlink_to(sys.executable)
            self.assertEqual(policy_python(explicit=str(interpreter)), str(interpreter))
            self.assertEqual(harbor_python(explicit=str(interpreter)), str(interpreter))
            self.assertNotEqual(str(interpreter), str(interpreter.resolve()))

    def test_explicit_then_config_then_environment_then_home(self):
        with patch.dict(
            os.environ,
            {"RLVR_POLICY_PYTHON": "/env/python", "RLVR_HARBOR_PYTHON": "/env/harbor"},
            clear=True,
        ):
            self.assertEqual(policy_python(), "/env/python")
            self.assertEqual(harbor_python(), "/env/harbor")
            self.assertEqual(policy_python({"policy_python": "/config/python"}), "/config/python")
            self.assertEqual(
                policy_python({"policy_python": "/config/python"}, "/explicit/python"),
                "/explicit/python",
            )
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("pathlib.Path.home", return_value=Path("/test-home")),
        ):
            self.assertEqual(policy_python(), "/test-home/rlvr-venv/bin/python")
            self.assertEqual(harbor_python(), "/test-home/harbor-venv/bin/python")


if __name__ == "__main__":
    unittest.main()
