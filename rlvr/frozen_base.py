"""Portable quantized-weight identity, distinct from device execution runtime."""

import hashlib
import json
from pathlib import Path


def files_digest(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def verify(config):
    cache = Path(config["frozen_base_cache"]).resolve()
    files = config["frozen_base_files"]
    required = {
        "model.safetensors",
        "config.json",
        "rlvr-base.json",
        "tokenizer.json",
        "tokenizer_config.json",
    }
    if not required <= set(files):
        raise ValueError("Frozen base manifest is incomplete")
    for name, digest in files.items():
        if Path(name).name != name or name in (".", ".."):
            raise ValueError("Frozen base filenames must be direct children")
        path = cache / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("Frozen base file missing or symlinked: " + name)
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                h.update(chunk)
        if h.hexdigest() != digest:
            raise ValueError("Frozen base file changed: " + name)
    origin = json.loads((cache / "rlvr-base.json").read_text())
    if (
        origin != config["expected_base_identity"]
        or origin["model"] != config["model"]
        or origin["revision"] != config["revision"]
    ):
        raise ValueError("Frozen weights do not match the requested model identity")
    return cache, origin, files_digest(files)
