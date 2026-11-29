"""Build a corpus directory from a snapshot alone, so it rebuilds byte for byte."""

import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from huquqim_ml.common.io import json_line, json_lines, sha256_hex, write_new_directory
from huquqim_ml.common.text import search_copy
from huquqim_ml.corpus.model import (
    CORPUS_SCHEMA_VERSION,
    SNAPSHOT_SCHEMA_VERSION,
    CorpusSlice,
    ProvisionRow,
    SearchRow,
    Snapshot,
)

MIN_TEXT_CHARACTERS = 50
CITABLE_KINDS = frozenset({"base", "insert"})
ENTRY_INTO_FORCE_HEADER = "Kuchga kirish sanasi"


def prepare_corpus(snapshot: Snapshot, output: Path) -> dict[str, Any]:
    """Validate ``snapshot`` and write a new corpus directory at ``output``."""
    if snapshot["schema_version"] != SNAPSHOT_SCHEMA_VERSION:
        raise ValueError(f"unsupported snapshot schema version: {snapshot['schema_version']}")
    corpus_slice = CorpusSlice(**snapshot["slice"])
    document = snapshot["document"]
    _check_document(document, corpus_slice)

    valid_from = _entry_into_force(document["header"])
    provisions: list[ProvisionRow] = []
    searches: list[SearchRow] = []
    excluded: Counter[str] = Counter()
    months: set[str] = set()
    for article in sorted(snapshot["articles"], key=lambda row: row["seq"]):
        if (
            (article["lex_uz_doc"], article["lang"]) != (document["id"], document["lang"])
            or article["annex_no"] != 0
            or not corpus_slice.contains(article["chapter"])
        ):
            raise ValueError(f"article seq {article['seq']} is outside the snapshot slice")
        text = article["text"]
        if article["status"] != "Y" or article["kind"] not in CITABLE_KINDS:
            excluded["not_in_force_or_not_article"] += 1
            continue
        if not text or len(text.strip()) < MIN_TEXT_CHARACTERS or "\x00" in text:
            excluded["short_or_invalid_text"] += 1
            continue
        if not article["article_id"] or not article["article_display"]:
            raise ValueError(f"article seq {article['seq']} has no locator")

        provision_id = (
            f"lexuz:{corpus_slice.document_id}:{corpus_slice.language}:0:{article['article_id']}"
        )
        if any(row["provision_version_id"] == provision_id for row in provisions):
            raise ValueError(f"duplicate provision ID: {provision_id}")
        months.add(article["snapshot_date"])
        provisions.append(
            {
                "provision_version_id": provision_id,
                "official_act_id": str(corpus_slice.document_id),
                "act_title": document["title"],
                "article_locator": article["article_display"],
                "source_language": corpus_slice.language,
                "source_url": document["url"],
                "source_text": text,
                "source_text_sha256": sha256_hex(text.encode("utf-8")),
                "retrieved_at": snapshot["retrieved_at"],
                "valid_from": valid_from,
                "valid_until_exclusive": None,
                "validity_reviewed": False,
                "validity_provenance": "act_entry_into_force" if valid_from else "unknown",
                "reviewed": False,
            }
        )
        searches.append(
            {
                "provision_version_id": provision_id,
                "search_text": search_copy(
                    f"{article['article_display']} {article['chapter']} {text}"
                ),
            }
        )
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
        "slice": corpus_slice.name,
        "export_snapshot_month": months.pop(),
        "excluded": dict(sorted(excluded.items())),
        "files": [
            {"path": name, "rows": rows, "sha256": sha256_hex(content)}
            for name, (content, rows) in contents.items()
        ],
    }
    write_new_directory(
        output,
        {name: content for name, (content, _) in contents.items()}
        | {"manifest.json": json_line(manifest)},
    )
    return manifest


def _check_document(document: dict[str, Any], corpus_slice: CorpusSlice) -> None:
    if (document["id"], document["lang"]) != (corpus_slice.document_id, corpus_slice.language):
        raise ValueError("snapshot document does not match its slice")
    if document["status"] != "Y":
        raise ValueError("document is not in force (status is not Y)")
    if document["source"] != "html" or document["other_lang_fallback"] is not False:
        raise ValueError("document text is not original HTML in this language")
    if not document["url"].startswith("https://lex.uz/"):
        raise ValueError("document URL is not on lex.uz")


def _entry_into_force(header: str | None) -> str | None:
    value = json.loads(header or "{}").get(ENTRY_INTO_FORCE_HEADER)
    if not value:
        return None
    return datetime.strptime(value, "%d.%m.%Y").date().isoformat()
