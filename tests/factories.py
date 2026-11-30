"""Synthetic lex.uz rows and a tiny Parquet export. None of this is real legal text."""

import json
import os
from pathlib import Path
from typing import Any

from huquqim_ml.corpus import WAGES, raw_page_path

WAGE_SCOPE = WAGES.documents[0]
assert WAGE_SCOPE.chapter is not None
WAGE_CHAPTER: str = WAGE_SCOPE.chapter

TEXT = "  SINOV MATNI. Mehnatga haq toʻlash.\nBu qator huquqiy manba emas, faqat test uchun.  "
RAW_PAGE_MTIME = 1_763_766_356  # 2025-11-21T23:05:56Z
DOCUMENT: dict[str, Any] = {
    "id": WAGE_SCOPE.document_id,
    "lang": "uz_latn",
    "title": "Synthetic metadata for the wage chapter",
    "url": "https://lex.uz/uz/docs/-6257288",
    "status": "Y",
    "source": "html",
    "other_lang_fallback": False,
    "header": '{"Kuchga kirish sanasi": "30.04.2023"}',
}


def article(seq: int, article_id: str, **changes: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "lex_uz_doc": WAGE_SCOPE.document_id,
        "lang": "uz_latn",
        "seq": seq,
        "annex_no": 0,
        "article_id": article_id,
        "article_display": f"{article_id}-modda",
        "chapter": WAGE_CHAPTER,
        "kind": "base",
        "status": "Y",
        "snapshot_date": "2026-11",
        "text": TEXT,
    }
    return row | changes


def snapshot(*articles: dict[str, Any]) -> dict[str, Any]:
    """A version 1 snapshot: one chapter of one document."""
    return {
        "schema_version": "1",
        "slice": {
            "name": WAGES.name,
            "document_id": WAGE_SCOPE.document_id,
            "language": WAGES.language,
            "chapter": WAGE_CHAPTER,
        },
        "source": {
            "parquet_shards": [{"path": "articles/uz_latn-0.parquet", "sha256": "a" * 64}],
            "raw_html": {"name": "-6257288.html.gz", "sha256": "b" * 64},
        },
        "retrieved_at": "2026-11-21T23:05:56Z",
        "document": dict(DOCUMENT),
        "articles": list(articles) or [article(10, "153")],
    }


def write_export(root: Path) -> Path:
    """Write a tiny Parquet export and raw pages under ``root``; return the raw folder.

    Document 1 is a second whole act for multi-document captures.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    (root / "documents").mkdir(parents=True)
    (root / "articles").mkdir()
    other_document = DOCUMENT | {"id": 1, "url": "https://lex.uz/uz/docs/1"}
    pq.write_table(
        pa.Table.from_pylist([DOCUMENT, other_document]),
        root / "documents" / "uz_latn-00000-of-00001.parquet",
    )
    rows = [
        article(12, "154"),
        article(10, "153"),
        article(11, "1", chapter="1-bob. Umumiy qoidalar"),
        article(13, "2", annex_no=1),
        article(14, "3") | {"lex_uz_doc": 1},
    ]
    pq.write_table(pa.Table.from_pylist(rows), root / "articles" / "uz_latn-00000-of-00001.parquet")
    raw_root = root / "raw"
    for document_id, content, mtime in (
        (WAGE_SCOPE.document_id, b"raw page", RAW_PAGE_MTIME),
        (1, b"other page", RAW_PAGE_MTIME + 60),
    ):
        page = raw_page_path(raw_root, document_id)
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_bytes(content)
        os.utime(page, (mtime, mtime))
    return raw_root


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def tree(directory: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted(directory.iterdir())}
