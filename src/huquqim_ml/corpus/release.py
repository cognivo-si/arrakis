"""Adapt a prepared article corpus to the evidence release index format."""

import json
from collections.abc import Collection
from pathlib import Path
from typing import Any

from huquqim_ml.common.io import json_line, json_lines, sha256_hex, write_new_directory
from huquqim_ml.corpus.model import ProvisionRow
from huquqim_ml.corpus.verify import verify_corpus

RELEASE_INDEX_SHAPE = "release-index-v1"


def release_index_text(row: ProvisionRow) -> str:
    return f"{row['act_title']} {row['article_locator']} {row['source_text']}"


def read_index_provisions(directory: Path) -> tuple[dict[str, Any], dict[str, ProvisionRow]]:
    """Read verified development provisions or the related scope of a Go release."""
    manifest = verify_corpus(directory)
    name = "related_corpus.jsonl" if "release_id" in manifest else "provisions.jsonl"
    if not any(entry["path"] == name for entry in manifest["files"]):
        if "release_id" in manifest:
            return manifest, {}
        raise ValueError("prepared corpus manifest is missing provisions.jsonl")
    rows: list[ProvisionRow] = [
        json.loads(line) for line in (directory / name).read_bytes().splitlines()
    ]
    return manifest, {row["provision_version_id"]: row for row in rows}


def write_corpus_release(
    output: Path, release_id: str, provisions: Collection[ProvisionRow]
) -> None:
    """Write the development corpus as the related scope of a local release."""
    latest = max((row["retrieved_at"] for row in provisions), default="1970-01-01T00:00:00Z")
    rows = sorted(provisions, key=lambda row: row["provision_version_id"])
    files = {
        "provisions.jsonl": (b"", 0),
        "rules.jsonl": (b"", 0),
        "channels.jsonl": (b"", 0),
        "related_corpus.jsonl": (json_lines({**row, "reviewed": False} for row in rows), len(rows)),
    }
    manifest = {
        "schema_version": "1",
        "release_id": release_id,
        "environment": "fixture",
        "created_at": latest,
        "corpus_snapshot": latest[:10],
        "files": [
            {"path": path, "rows": count, "sha256": sha256_hex(content)}
            for path, (content, count) in files.items()
        ],
    }
    write_new_directory(
        output,
        {path: content for path, (content, _) in files.items()}
        | {"manifest.json": json_line(manifest)},
    )
