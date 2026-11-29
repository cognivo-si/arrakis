"""Shapes shared by capture, build and verify: slices, snapshots and corpus rows."""

from dataclasses import dataclass
from typing import Any, TypedDict

SNAPSHOT_SCHEMA_VERSION = "1"
CORPUS_SCHEMA_VERSION = "1"

Snapshot = dict[str, Any]


@dataclass(frozen=True)
class CorpusSlice:
    """One chapter of the main act (annex 0) of one document in one language."""

    name: str
    document_id: int
    language: str
    chapter: str

    def contains(self, chapter: str | None) -> bool:
        return chapter == self.chapter or (chapter or "").startswith(f"{self.chapter} / ")


WAGES = CorpusSlice(
    name="wages",
    document_id=-6257288,  # Labor Code, in force from 30.04.2023
    language="uz_latn",
    chapter="15-bob. Mehnatga haq toʻlash",
)


class ProvisionRow(TypedDict):
    """One row of ``provisions.jsonl``; matches ``contracts/provision.schema.json``."""

    provision_version_id: str
    official_act_id: str
    act_title: str
    article_locator: str
    source_language: str
    source_url: str
    source_text: str
    source_text_sha256: str
    retrieved_at: str
    valid_from: str | None
    valid_until_exclusive: str | None
    validity_reviewed: bool
    validity_provenance: str
    reviewed: bool


class SearchRow(TypedDict):
    """One row of ``search.jsonl``."""

    provision_version_id: str
    search_text: str
