from pathlib import Path

import pytest

from huquqim_ml.common.io import sha256_hex
from huquqim_ml.corpus import (
    CORE,
    CORPUS_SPECS,
    WAGES,
    CorpusSpec,
    DocumentScope,
    capture_snapshot,
    prepare_corpus,
    raw_page_path,
)
from tests.factories import WAGE_SCOPE, read_rows, write_export

TWO_ACTS = CorpusSpec("two-acts", "uz_latn", (WAGE_SCOPE, DocumentScope(1)))


def test_raw_page_path_follows_the_crawler_layout() -> None:
    assert raw_page_path(Path("raw"), -6257288) == Path("raw/288/-6257288.html.gz")
    assert raw_page_path(Path("raw"), -4704) == Path("raw/704/-4704.html.gz")
    assert raw_page_path(Path("raw"), 1) == Path("raw/001/1.html.gz")


def test_capture_reads_only_the_chapter_and_pins_its_sources(tmp_path: Path) -> None:
    raw_root = write_export(tmp_path / "export")

    captured = capture_snapshot(tmp_path / "export", raw_root, WAGES)

    assert captured["schema_version"] == "2"
    assert captured["corpus"] == {"name": "wages", "language": "uz_latn"}
    (document,) = captured["documents"]
    assert document["scope"] == {
        "document_id": WAGE_SCOPE.document_id,
        "chapter": WAGE_SCOPE.chapter,
    }
    assert [row["article_id"] for row in document["articles"]] == ["153", "154"]
    assert document["retrieved_at"] == "2025-11-21T23:05:56Z"
    assert document["raw_html"] == {"name": "-6257288.html.gz", "sha256": sha256_hex(b"raw page")}
    assert [shard["path"] for shard in captured["source"]["parquet_shards"]] == [
        "documents/uz_latn-00000-of-00001.parquet",
        "articles/uz_latn-00000-of-00001.parquet",
    ]


def test_captures_several_acts_each_with_its_own_page_and_date(tmp_path: Path) -> None:
    raw_root = write_export(tmp_path / "export")

    captured = capture_snapshot(tmp_path / "export", raw_root, TWO_ACTS)
    wage, other = captured["documents"]

    assert [row["article_id"] for row in other["articles"]] == ["3"]  # the whole act
    assert other["scope"] == {"document_id": 1, "chapter": None}
    assert other["retrieved_at"] == "2025-11-21T23:06:56Z"
    assert other["raw_html"]["sha256"] == sha256_hex(b"other page")
    assert wage["retrieved_at"] != other["retrieved_at"]

    prepare_corpus(captured, tmp_path / "corpus")
    rows = read_rows(tmp_path / "corpus" / "provisions.jsonl")
    assert [(r["official_act_id"], r["retrieved_at"]) for r in rows] == [
        ("-6257288", "2025-11-21T23:05:56Z"),
        ("-6257288", "2025-11-21T23:05:56Z"),
        ("1", "2025-11-21T23:06:56Z"),
    ]


def test_capture_needs_every_raw_page(tmp_path: Path) -> None:
    raw_root = write_export(tmp_path / "export")
    raw_page_path(raw_root, 1).unlink()

    with pytest.raises(FileNotFoundError):
        capture_snapshot(tmp_path / "export", raw_root, TWO_ACTS)


def test_capture_rejects_a_document_missing_from_the_export(tmp_path: Path) -> None:
    raw_root = write_export(tmp_path / "export")
    missing = CorpusSpec("missing", "uz_latn", (WAGE_SCOPE, DocumentScope(2)))
    page = raw_page_path(raw_root, 2)
    page.parent.mkdir(parents=True)
    page.write_bytes(b"page")

    with pytest.raises(ValueError, match="expected one row for document 2, found 0"):
        capture_snapshot(tmp_path / "export", raw_root, missing)


def test_specs_are_registered_and_need_distinct_documents() -> None:
    assert set(CORPUS_SPECS) == {"wages", "core", "core_ru", "broad"}
    assert CORPUS_SPECS["wages"] == WAGES
    assert CORPUS_SPECS["core"] == CORE
    assert len(CORE.documents) == 6
    with pytest.raises(ValueError, match="distinct documents"):
        CorpusSpec("twice", "uz_latn", (DocumentScope(1), DocumentScope(1)))
    with pytest.raises(ValueError, match="distinct documents"):
        CorpusSpec("empty", "uz_latn", ())


def test_core_ru_selects_russian_main_acts() -> None:
    spec = CORPUS_SPECS["core_ru"]
    assert spec.language == "ru"
    assert spec.documents == tuple(
        DocumentScope(doc_id) for doc_id in (6257291, 111181, 180550, 104723, 106134, 14643)
    )


def test_broad_extends_core_with_whole_uzbek_acts() -> None:
    spec = CORPUS_SPECS["broad"]
    assert spec.language == "uz_latn"
    assert spec.documents[: len(CORE.documents)] == CORE.documents
    assert len(spec.documents) == 29
    assert all(scope.chapter is None for scope in spec.documents)
