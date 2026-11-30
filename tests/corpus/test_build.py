from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft7Validator

from huquqim_ml.common.io import sha256_hex
from huquqim_ml.contracts import load_schema
from huquqim_ml.corpus import prepare_corpus, read_snapshot
from tests.factories import DOCUMENT, TEXT, article, read_rows, snapshot, tree


@pytest.fixture(scope="module")
def provision_validator() -> Draft7Validator:
    return Draft7Validator(load_schema("provision"))


def test_provisions_match_the_contract_and_keep_exact_text(
    tmp_path: Path, provision_validator: Draft7Validator
) -> None:
    manifest = prepare_corpus(snapshot(), tmp_path / "corpus")

    (provision,) = read_rows(tmp_path / "corpus" / "provisions.jsonl")
    assert list(provision_validator.iter_errors(provision)) == []
    assert provision["provision_version_id"] == "lexuz:-6257288:uz_latn:0:153"
    assert provision["official_act_id"] == "-6257288"
    assert provision["source_text"] == TEXT
    assert provision["source_text_sha256"] == sha256_hex(TEXT.encode("utf-8"))
    assert provision["retrieved_at"] == "2026-11-21T23:05:56Z"
    assert provision["valid_from"] == "2023-04-30"
    assert provision["validity_provenance"] == "act_entry_into_force"
    assert provision["validity_reviewed"] is False
    assert provision["reviewed"] is False
    assert manifest["export_snapshot_month"] == "2026-11"


def test_search_copy_is_separate_and_normalized(tmp_path: Path) -> None:
    prepare_corpus(snapshot(), tmp_path / "corpus")

    (search,) = read_rows(tmp_path / "corpus" / "search.jsonl")
    assert search["provision_version_id"] == "lexuz:-6257288:uz_latn:0:153"
    assert search["search_text"].startswith("153-modda 15-bob. mehnatga haq to'lash")
    assert "\n" not in search["search_text"]


def test_excludes_repealed_non_article_and_short_rows(tmp_path: Path) -> None:
    manifest = prepare_corpus(
        snapshot(
            article(10, "153"),
            article(11, "154", status="R"),
            article(12, "_front", kind=None),
            article(13, "155", text="Juda qisqa."),
        ),
        tmp_path / "corpus",
    )

    assert manifest["excluded"] == {"not_in_force_or_not_article": 2, "short_or_invalid_text": 1}
    assert [row["path"] for row in manifest["files"]] == [
        "snapshot.json",
        "provisions.jsonl",
        "search.jsonl",
    ]
    assert {row["path"]: row["rows"] for row in manifest["files"]}["provisions.jsonl"] == 1


def test_rebuild_from_its_own_snapshot_is_byte_identical(tmp_path: Path) -> None:
    prepare_corpus(snapshot(article(11, "154"), article(10, "153")), tmp_path / "first")
    prepare_corpus(read_snapshot(tmp_path / "first"), tmp_path / "second")

    assert tree(tmp_path / "first") == tree(tmp_path / "second")


def test_rejects_duplicate_provision_without_writing(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="duplicate provision ID"):
        prepare_corpus(snapshot(article(10, "153"), article(11, "153")), tmp_path / "corpus")
    assert not (tmp_path / "corpus").exists()


def test_never_replaces_existing_output(tmp_path: Path) -> None:
    existing = tmp_path / "corpus"
    existing.mkdir()
    (existing / "keep.txt").write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError):
        prepare_corpus(snapshot(), existing)
    assert tree(existing) == {"keep.txt": b"keep"}


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("status", "R", "not in force"),
        ("other_lang_fallback", True, "not original HTML"),
        ("url", "https://example.com/doc", "not on lex.uz"),
        ("id", 123, "does not match its scope"),
    ],
)
def test_rejects_an_out_of_scope_document(
    tmp_path: Path, field: str, value: Any, message: str
) -> None:
    data = snapshot()
    data["document"][field] = value

    with pytest.raises(ValueError, match=message):
        prepare_corpus(data, tmp_path / "corpus")


def test_rejects_an_article_outside_the_slice(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="outside its scope"):
        prepare_corpus(snapshot(article(10, "1", chapter="1-bob. Umumiy qoidalar")), tmp_path / "c")


def test_rejects_an_unsupported_snapshot_version(tmp_path: Path) -> None:
    data = snapshot()
    data["schema_version"] = "9"

    with pytest.raises(ValueError, match="unsupported snapshot schema version: 9"):
        prepare_corpus(data, tmp_path / "corpus")


def test_rejects_a_version_2_snapshot_with_a_repeated_document(tmp_path: Path) -> None:
    entry = {
        "scope": {"document_id": DOCUMENT["id"], "chapter": None},
        "document": dict(DOCUMENT),
        "raw_html": {"name": "-6257288.html.gz", "sha256": "b" * 64},
        "retrieved_at": "2026-11-21T23:05:56Z",
        "articles": [article(10, "153")],
    }
    data = {
        "schema_version": "2",
        "corpus": {"name": "twice", "language": "uz_latn"},
        "source": {"parquet_shards": []},
        "documents": [entry, entry],
    }

    with pytest.raises(ValueError, match="distinct documents"):
        prepare_corpus(data, tmp_path / "corpus")
