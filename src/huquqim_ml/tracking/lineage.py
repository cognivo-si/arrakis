"""Stable identities for configuration, data and model artifacts."""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from huquqim_ml.common.io import file_sha256 as file_sha256
from huquqim_ml.tracking.security import _TOKEN


def fingerprint(value: Any) -> str:
    """SHA-256 of canonical JSON."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def weights_sha256(path: Path) -> str:
    """Hash a weights file or a nonempty tree of (relative filename, file digest) pairs."""

    def required_digest(file: Path) -> str:
        digest = file_sha256(file)
        if digest is None:
            raise ValueError("LLM weights must contain regular files")
        return digest

    if path.is_file():
        return required_digest(path)
    if not path.is_dir():
        raise ValueError("LLM weights path must be a file or a nonempty directory")

    def fail(error: OSError) -> None:
        raise error

    entries = []
    for directory, _, files in path.walk(on_error=fail):
        for name in files:
            file = directory / name
            entries.append((file.relative_to(path).as_posix(), required_digest(file)))
    if not entries:
        raise ValueError("LLM weights directory is empty")
    return fingerprint(sorted(entries))


def _digests(values: Mapping[str, Any]) -> dict[str, str]:
    """Data identities: single-token values only, so a path or text never becomes a tag."""
    return {
        key: value
        for key, value in values.items()
        if isinstance(value, str) and _TOKEN.fullmatch(value)
    }
