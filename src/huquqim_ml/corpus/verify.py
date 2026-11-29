"""Check a corpus directory against its manifest and read back its snapshot."""

import json
from pathlib import Path
from typing import Any

from huquqim_ml.common.io import sha256_hex
from huquqim_ml.corpus.model import CORPUS_SCHEMA_VERSION, Snapshot


def verify_corpus(directory: Path) -> dict[str, Any]:
    """Check every file listed in the manifest against its SHA-256; return the manifest."""
    manifest: dict[str, Any] = json.loads((directory / "manifest.json").read_bytes())
    if manifest["schema_version"] != CORPUS_SCHEMA_VERSION:
        raise ValueError(f"unsupported corpus schema version: {manifest['schema_version']}")
    for entry in manifest["files"]:
        if sha256_hex((directory / entry["path"]).read_bytes()) != entry["sha256"]:
            raise ValueError(f"{entry['path']} hash mismatch in {directory}")
    return manifest


def read_snapshot(directory: Path) -> Snapshot:
    """Return the snapshot of a verified corpus directory."""
    verify_corpus(directory)
    snapshot: Snapshot = json.loads((directory / "snapshot.json").read_bytes())
    return snapshot
