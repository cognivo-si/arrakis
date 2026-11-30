"""Read a corpus spec's documents from the lex.uz Parquet export into a snapshot.

A snapshot records exactly which source rows were read and the evidence that
pins them: Parquet shard hashes and, per document, the raw HTML hash and
download time.
"""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from huquqim_ml.common.io import sha256_hex
from huquqim_ml.corpus.model import SNAPSHOT_SCHEMA_VERSION, WAGES, CorpusSpec, Snapshot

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


def raw_page_path(raw_root: Path, document_id: int) -> Path:
    """Where the crawler stores a document's page: ``<last three digits>/<id>.html.gz``."""
    return raw_root / f"{abs(document_id) % 1000:03d}" / f"{document_id}.html.gz"


def capture_snapshot(source: Path, raw_root: Path, spec: CorpusSpec = WAGES) -> Snapshot:
    """Read ``spec`` from the Parquet export at ``source`` into a snapshot.

    Each document's raw page under ``raw_root`` is hashed, and its modification
    time is recorded as that document's ``retrieved_at``.
    """
    import pyarrow.dataset as ds

    pages = {}
    for scope in spec.documents:
        page = raw_page_path(raw_root, scope.document_id)
        content = page.read_bytes()
        pages[scope.document_id] = {
            "raw_html": {"name": page.name, "sha256": sha256_hex(content)},
            "retrieved_at": datetime.fromtimestamp(page.stat().st_mtime, UTC).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            ),
        }

    shards: list[dict[str, Any]] = []
    paths: dict[str, list[Path]] = {}
    before: dict[Path, tuple[int, int]] = {}
    for group in ("documents", "articles"):
        paths[group] = sorted((source / group).glob(f"{spec.language}-*.parquet"))
        if not paths[group]:
            raise ValueError(f"no {spec.language} shards under {source / group}")
        for path in paths[group]:
            stat = path.stat()
            before[path] = (stat.st_size, stat.st_mtime_ns)
            shards.append(
                {
                    "path": path.relative_to(source).as_posix(),
                    "sha256": sha256_hex(path.read_bytes()),
                }
            )

    ids = [scope.document_id for scope in spec.documents]
    language = ds.field("lang") == spec.language
    documents = (
        ds.dataset(paths["documents"], format="parquet")
        .to_table(columns=list(DOCUMENT_FIELDS), filter=ds.field("id").isin(ids) & language)
        .to_pylist()
    )
    articles = (
        ds.dataset(paths["articles"], format="parquet")
        .to_table(
            columns=list(ARTICLE_FIELDS),
            filter=ds.field("lex_uz_doc").isin(ids) & language & (ds.field("annex_no") == 0),
        )
        .to_pylist()
    )
    for path, (size, mtime) in before.items():
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (size, mtime):
            raise ValueError(f"source shard changed during capture: {path.name}")

    captured = []
    for scope in spec.documents:
        rows = [row for row in documents if row["id"] == scope.document_id]
        if len(rows) != 1:
            raise ValueError(
                f"expected one row for document {scope.document_id}, found {len(rows)}"
            )
        captured.append(
            {
                "scope": {"document_id": scope.document_id, "chapter": scope.chapter},
                "document": rows[0],
                **pages[scope.document_id],
                "articles": sorted(
                    (
                        row
                        for row in articles
                        if row["lex_uz_doc"] == scope.document_id and scope.contains(row["chapter"])
                    ),
                    key=lambda row: row["seq"],
                ),
            }
        )
    return {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "corpus": {"name": spec.name, "language": spec.language},
        "source": {"parquet_shards": shards},
        "documents": captured,
    }
