"""Shapes shared by capture, build and verify: corpus specs, snapshots and corpus rows."""

from dataclasses import dataclass
from typing import Any, TypedDict

# Version 2 holds several documents; version 1 (one chapter of one document) is
# still read so that corpora captured with it rebuild byte for byte.
SNAPSHOT_SCHEMA_VERSION = "2"
SNAPSHOT_SCHEMA_VERSIONS = ("1", "2")
CORPUS_SCHEMA_VERSION = "1"

Snapshot = dict[str, Any]


@dataclass(frozen=True)
class DocumentScope:
    """The main act (annex 0) of one document, or one chapter of it."""

    document_id: int
    chapter: str | None = None

    def contains(self, chapter: str | None) -> bool:
        if self.chapter is None:
            return True
        return chapter == self.chapter or (chapter or "").startswith(f"{self.chapter} / ")


@dataclass(frozen=True)
class CorpusSpec:
    """A named set of documents in one language."""

    name: str
    language: str
    documents: tuple[DocumentScope, ...]

    def __post_init__(self) -> None:
        ids = [scope.document_id for scope in self.documents]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError(f"corpus {self.name} needs distinct documents")


LABOR_CODE = -6257288  # in force from 30.04.2023

WAGES = CorpusSpec(
    name="wages",
    language="uz_latn",
    documents=(DocumentScope(LABOR_CODE, "15-bob. Mehnatga haq toʻlash"),),
)

# Whole acts for the journeys in the design: wages and employment, purchases,
# housing and family. Neighbouring acts give retrieval realistic distractors.
CORE = CorpusSpec(
    name="core",
    language="uz_latn",
    documents=(
        DocumentScope(LABOR_CODE),
        DocumentScope(-111189),  # Civil Code, part one
        DocumentScope(-180552),  # Civil Code, part two
        DocumentScope(-104720),  # Family Code
        DocumentScope(-106136),  # Housing Code
        DocumentScope(-4704),  # Law on the Protection of Consumer Rights
    ),
)

# LexUZ language-switcher counterparts of the CORE acts have their own document IDs.
CORE_RU = CorpusSpec(
    name="core_ru",
    language="ru",
    documents=(
        DocumentScope(6257291),  # Labor Code
        DocumentScope(111181),  # Civil Code, part one
        DocumentScope(180550),  # Civil Code, part two
        DocumentScope(104723),  # Family Code
        DocumentScope(106134),  # Housing Code
        DocumentScope(14643),  # Law on the Protection of Consumer Rights
    ),
)

CORPUS_SPECS = {spec.name: spec for spec in (WAGES, CORE, CORE_RU)}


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
