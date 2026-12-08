"""Portable interpreter defaults and frozen container identities."""

import os
from pathlib import Path
import re


def policy_python(config=None, explicit=None):
    """The CUDA policy uses Python 3.10, independently of Harbor's Python 3.12."""
    value = explicit or (config or {}).get("policy_python") or os.environ.get("RLVR_POLICY_PYTHON")
    # Keep venv symlinks: resolving them would select the system interpreter.
    return str(
        Path(value).expanduser().absolute() if value else Path.home() / "rlvr-venv/bin/python"
    )


def harbor_python(config=None, explicit=None):
    value = explicit or (config or {}).get("harbor_python") or os.environ.get("RLVR_HARBOR_PYTHON")
    return str(
        Path(value).expanduser().absolute() if value else Path.home() / "harbor-venv/bin/python"
    )


def require_frozen_image(config):
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", config.get("agent_image", "")):
        raise ValueError(
            "Use a prepared configuration with an immutable image ID. "
            "Run python -m rlvr.configure --output artifacts/repair-config.json first."
        )
