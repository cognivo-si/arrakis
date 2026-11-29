from pathlib import Path

import pytest

from huquqim_ml.common.io import sha256_hex
from huquqim_ml.corpus import WAGES, capture_snapshot
from tests.factories import write_export


def test_capture_reads_only_the_slice_and_pins_its_sources(tmp_path: Path) -> None:
    raw_html = write_export(tmp_path / "export")

    captured = capture_snapshot(tmp_path / "export", raw_html)

    assert [row["article_id"] for row in captured["articles"]] == ["153", "154"]
    assert captured["document"]["id"] == WAGES.document_id
    assert captured["retrieved_at"] == "2025-11-21T23:05:56Z"
    assert captured["source"]["raw_html"] == {
        "name": "-6257288.html.gz",
        "sha256": sha256_hex(b"raw page"),
    }
    assert [shard["path"] for shard in captured["source"]["parquet_shards"]] == [
        "documents/uz_latn-00000-of-00001.parquet",
        "articles/uz_latn-00000-of-00001.parquet",
    ]


def test_capture_rejects_the_raw_page_of_another_document(tmp_path: Path) -> None:
    write_export(tmp_path / "export")
    other_page = tmp_path / "export" / "1.html.gz"
    other_page.write_bytes(b"other")

    with pytest.raises(ValueError, match="is not document"):
        capture_snapshot(tmp_path / "export", other_page)
