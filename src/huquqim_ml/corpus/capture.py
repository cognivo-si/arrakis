"""Read one slice of the lex.uz Parquet export into a snapshot.

A snapshot records exactly which source rows were read and the evidence that
pins them: Parquet shard hashes, and the raw HTML hash and download time.
"""

from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from huquqim_ml.common.io import sha256_hex
from huquqim_ml.corpus.model import SNAPSHOT_SCHEMA_VERSION, WAGES, CorpusSlice, Snapshot

DOCUMENT_FIELDS = (
    "id",
    "lang",
    "title",
    "url",
    "status",
    "source",
    "other_lang_fallback",
    "header",
)
ARTICLE_FIELDS = (
    "lex_uz_doc",
    "lang",
    "seq",
    "annex_no",
    "article_id",
    "article_display",
    "chapter",
    "kind",
    "status",
    "snapshot_date",
    "text",
)


def capture_snapshot(source: Path, raw_html: Path, corpus_slice: CorpusSlice = WAGES) -> Snapshot:
    """Read one slice from the Parquet export at ``source`` into a snapshot.

    ``raw_html`` is the downloaded lex.uz page for the slice's document; its
    modification time is recorded as ``retrieved_at``.
    """
    import pyarrow.dataset as ds

    if not raw_html.name.startswith(f"{corpus_slice.document_id}."):
        raise ValueError(f"raw HTML {raw_html.name} is not document {corpus_slice.document_id}")
    raw_bytes = raw_html.read_bytes()
    retrieved_at = datetime.fromtimestamp(raw_html.stat().st_mtime, UTC)

    shards: list[dict[str, Any]] = []
    paths: dict[str, list[Path]] = {}
    before: dict[Path, tuple[int, int]] = {}
    for group in ("documents", "articles"):
        paths[group] = sorted((source / group).glob(f"{corpus_slice.language}-*.parquet"))
        if not paths[group]:
            raise ValueError(f"no {corpus_slice.language} shards under {source / group}")
        for path in paths[group]:
            stat = path.stat()
            before[path] = (stat.st_size, stat.st_mtime_ns)
            shards.append(
                {
                    "path": path.relative_to(source).as_posix(),
                    "sha256": sha256_hex(path.read_bytes()),
                }
            )

    in_document = (ds.field("lang") == corpus_slice.language) & (ds.field("annex_no") == 0)
    documents = (
        ds.dataset(paths["documents"], format="parquet")
        .to_table(
            columns=list(DOCUMENT_FIELDS),
            filter=(ds.field("id") == corpus_slice.document_id)
            & (ds.field("lang") == corpus_slice.language),
        )
        .to_pylist()
    )
    articles = (
        ds.dataset(paths["articles"], format="parquet")
        .to_table(
            columns=list(ARTICLE_FIELDS),
            filter=(ds.field("lex_uz_doc") == corpus_slice.document_id) & in_document,
        )
        .to_pylist()
    )
    for path, (size, mtime) in before.items():
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (size, mtime):
            raise ValueError(f"source shard changed during capture: {path.name}")
    if len(documents) != 1:
        raise ValueError(f"expected one document row, found {len(documents)}")

    return {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "slice": asdict(corpus_slice),
        "source": {
            "parquet_shards": shards,
            "raw_html": {"name": raw_html.name, "sha256": sha256_hex(raw_bytes)},
        },
        "retrieved_at": retrieved_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "document": documents[0],
        "articles": sorted(
            (row for row in articles if corpus_slice.contains(row["chapter"])),
            key=lambda row: row["seq"],
        ),
    }
