"""Build a corpus directory from a snapshot alone, so it rebuilds byte for byte."""

import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from huquqim_ml.common.io import json_line, json_lines, sha256_hex, write_new_directory
from huquqim_ml.common.text import search_copy
from huquqim_ml.corpus.model import (
    CORPUS_SCHEMA_VERSION,
    SNAPSHOT_SCHEMA_VERSIONS,
    DocumentScope,
    ProvisionRow,
    SearchRow,
    Snapshot,
)

MIN_TEXT_CHARACTERS = 50
CITABLE_KINDS = frozenset({"base", "insert"})
ENTRY_INTO_FORCE_HEADER = "Kuchga kirish sanasi"


@dataclass(frozen=True)
class _CapturedDocument:
    scope: DocumentScope
    document: dict[str, Any]
    retrieved_at: str
    articles: list[dict[str, Any]]


def prepare_corpus(snapshot: Snapshot, output: Path) -> dict[str, Any]:
    """Validate ``snapshot`` and write a new corpus directory at ``output``."""
    name, language, documents = _read(snapshot)
    provisions: list[ProvisionRow] = []
    searches: list[SearchRow] = []
    excluded: Counter[str] = Counter()
    months: set[str] = set()
    for captured in documents:
        rows, searched, skipped, seen_months = _document_rows(captured, language)
        provisions += rows
        searches += searched
        excluded += skipped
        months |= seen_months
    if not provisions:
        raise ValueError("no eligible provisions in the snapshot")
    if len(months) != 1:
        raise ValueError(f"expected one export snapshot month, found {sorted(months)}")

    contents = {
        "snapshot.json": (json_line(snapshot), 1),
        "provisions.jsonl": (json_lines(provisions), len(provisions)),
        "search.jsonl": (json_lines(searches), len(searches)),
    }
    manifest = {
        "schema_version": CORPUS_SCHEMA_VERSION,
        "environment": "development",
        "slice": name,
        "export_snapshot_month": months.pop(),
        "excluded": dict(sorted(excluded.items())),
        "files": [
            {"path": path, "rows": rows, "sha256": sha256_hex(content)}
            for path, (content, rows) in contents.items()
        ],
    }
    write_new_directory(
        output,
        {path: content for path, (content, _) in contents.items()}
        | {"manifest.json": json_line(manifest)},
    )
    return manifest


def _read(snapshot: Snapshot) -> tuple[str, str, list[_CapturedDocument]]:
    """Return the corpus name, language and documents of a version 1 or 2 snapshot."""
    version = snapshot.get("schema_version")
    if version not in SNAPSHOT_SCHEMA_VERSIONS:
        raise ValueError(f"unsupported snapshot schema version: {version}")
    if version == "1":
        corpus_slice = snapshot["slice"]
        scope = DocumentScope(corpus_slice["document_id"], corpus_slice["chapter"])
        documents = [
            _CapturedDocument(
                scope, snapshot["document"], snapshot["retrieved_at"], snapshot["articles"]
            )
        ]
        return corpus_slice["name"], corpus_slice["language"], documents
    documents = [
        _CapturedDocument(
            DocumentScope(**entry["scope"]),
            entry["document"],
            entry["retrieved_at"],
            entry["articles"],
        )
        for entry in snapshot["documents"]
    ]
    ids = [captured.scope.document_id for captured in documents]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("snapshot needs distinct documents")
    return snapshot["corpus"]["name"], snapshot["corpus"]["language"], documents


def _document_rows(
    captured: _CapturedDocument, language: str
) -> tuple[list[ProvisionRow], list[SearchRow], Counter[str], set[str]]:
    scope, document = captured.scope, captured.document
    _check_document(document, scope, language)
    valid_from = _entry_into_force(document["header"])
    provisions: list[ProvisionRow] = []
    searches: list[SearchRow] = []
    excluded: Counter[str] = Counter()
    months: set[str] = set()
    for article in sorted(captured.articles, key=lambda row: row["seq"]):
        if (
            (article["lex_uz_doc"], article["lang"]) != (document["id"], document["lang"])
            or article["annex_no"] != 0
            or not scope.contains(article["chapter"])
        ):
            raise ValueError(
                f"document {scope.document_id} article seq {article['seq']} is outside its scope"
            )
        text = article["text"]
        if article["status"] != "Y" or article["kind"] not in CITABLE_KINDS:
            excluded["not_in_force_or_not_article"] += 1
            continue
        if not text or len(text.strip()) < MIN_TEXT_CHARACTERS or "\x00" in text:
            excluded["short_or_invalid_text"] += 1
            continue
        if not article["article_id"] or not article["article_display"]:
            raise ValueError(
                f"document {scope.document_id} article seq {article['seq']} has no locator"
            )

        provision_id = f"lexuz:{scope.document_id}:{language}:0:{article['article_id']}"
        if any(row["provision_version_id"] == provision_id for row in provisions):
            raise ValueError(f"duplicate provision ID: {provision_id}")
        months.add(article["snapshot_date"])
        provisions.append(
            {
                "provision_version_id": provision_id,
                "official_act_id": str(scope.document_id),
                "act_title": document["title"],
                "article_locator": article["article_display"],
                "source_language": language,
                "source_url": document["url"],
                "source_text": text,
                "source_text_sha256": sha256_hex(text.encode("utf-8")),
                "retrieved_at": captured.retrieved_at,
                "valid_from": valid_from,
                "valid_until_exclusive": None,
                "validity_reviewed": False,
                "validity_provenance": "act_entry_into_force" if valid_from else "unknown",
                "reviewed": False,
            }
        )
        heading = [article["article_display"], article["chapter"], text]
        searches.append(
            {
                "provision_version_id": provision_id,
                "search_text": search_copy(" ".join(part for part in heading if part)),
            }
        )
    return provisions, searches, excluded, months


def _check_document(document: dict[str, Any], scope: DocumentScope, language: str) -> None:
    if (document["id"], document["lang"]) != (scope.document_id, language):
        raise ValueError(f"snapshot document {document['id']} does not match its scope")
    if document["status"] != "Y":
        raise ValueError(f"document {document['id']} is not in force (status is not Y)")
    if document["source"] != "html" or document["other_lang_fallback"] is not False:
        raise ValueError(f"document {document['id']} text is not original HTML in this language")
    if not document["url"].startswith("https://lex.uz/"):
        raise ValueError(f"document {document['id']} URL is not on lex.uz")


def _entry_into_force(header: str | None) -> str | None:
    value = json.loads(header or "{}").get(ENTRY_INTO_FORCE_HEADER)
    if not value:
        return None
    return datetime.strptime(value, "%d.%m.%Y").date().isoformat()
