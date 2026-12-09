import json
import os
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from huquqim_ml.common.io import sha256_hex
from huquqim_ml.retrieval.bm25 import Bm25Index
from huquqim_ml.retrieval.dense import (
    BGE_SPEC,
    BGE_WIDTH,
    BgeEncoder,
    DenseIndex,
    PassageVectors,
    build_vector_files,
    fused_scores,
    load_vectors,
    rank_passages,
    search_ranked,
)
from huquqim_ml.retrieval.release import build_indexes, load_index
from huquqim_ml.retrieval.scopes import JourneyScopeUnavailable

WAGES = "lexuz:-6257288:uz_latn:0:253"
PURCHASE = "lexuz:-4704:uz_latn:0:13"
RELEASE = Path(__file__).parents[1] / "fixtures" / "release"


class FakeEncoder:
    def offsets(self, text: str) -> list[tuple[int, int]]:
        return [(index, index + 1) for index in range(len(text))]

    def passage_bytes(self, texts: list[str]) -> bytes:
        vector = struct.pack("<f", 1) + bytes((BGE_WIDTH - 1) * 4)
        return vector * len(texts)

    def score(self, question: str, passages: PassageVectors) -> list[float]:
        return [0.2 if pid == WAGES else 0.9 for pid in passages.ids]


def test_best_chunk_and_rrf_have_deterministic_scores() -> None:
    assert rank_passages([WAGES, PURCHASE, WAGES], [0.1, 0.5, 0.9], 2) == [WAGES, PURCHASE]
    assert rank_passages([WAGES, PURCHASE], [0.5, 0.5], 2) == [PURCHASE, WAGES]
    assert fused_scores([WAGES, WAGES, PURCHASE], [PURCHASE, WAGES]) == [
        (PURCHASE, 1 / 61 + 1 / 62),
        (WAGES, 1 / 61 + 1 / 62),
    ]


def test_chunk_files_round_trip_and_reject_corruption(tmp_path: Path) -> None:
    files, metadata = build_vector_files([(WAGES, "x" * 710), (PURCHASE, "y")], FakeEncoder())
    for name, content in files.items():
        (tmp_path / name).write_bytes(content)
    assert metadata["chunk_tokens"] == 384
    assert metadata["chunk_overlap"] == 64
    assert metadata["dtype"] == "float32"
    assert metadata["shape"] == [4, BGE_WIDTH]
    chunk_rows = [json.loads(line) for line in files["chunks.jsonl"].splitlines()]
    assert [row["chunk"] for row in chunk_rows] == [0, 1, 2, 0]
    assert load_vectors(tmp_path, metadata, [WAGES, PURCHASE]).ids == (
        WAGES,
        WAGES,
        WAGES,
        PURCHASE,
    )
    with pytest.raises(ValueError, match="scope"):
        load_vectors(tmp_path, metadata, [PURCHASE])
    (tmp_path / "passages.f32").write_bytes(files["passages.f32"][::-1])
    with pytest.raises(ValueError, match="checksum"):
        load_vectors(tmp_path, metadata, [WAGES, PURCHASE])


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_every_retriever_applies_journey_before_cutoff(mode: str, tmp_path: Path) -> None:
    files, metadata = build_vector_files([(WAGES, "wages"), (PURCHASE, "purchase")], FakeEncoder())
    for name, content in files.items():
        (tmp_path / name).write_bytes(content)
    vectors = load_vectors(tmp_path, metadata, [WAGES, PURCHASE])
    dense = DenseIndex(vectors, {WAGES: "253", PURCHASE: "13"}, FakeEncoder())
    bm25 = Bm25Index({WAGES: "wages common", PURCHASE: "common common common"})
    if mode == "hybrid":
        full = search_ranked(bm25, dense, mode, "common", 2)
        scoped = search_ranked(bm25, dense, mode, "common", 1, journey="wages")
        assert scoped[0].score == full[1].score
    assert search_ranked(bm25, dense, mode, "common", 1)[0].provision_version_id == PURCHASE
    assert (
        search_ranked(bm25, dense, mode, "common", 1, journey="wages")[0].provision_version_id
        == WAGES
    )
    assert (
        search_ranked(bm25, dense, mode, "common", 1, journey="mixed")[0].provision_version_id
        == PURCHASE
    )


def test_hybrid_keeps_lexical_only_hit_and_its_locator() -> None:
    encoder = FakeEncoder()
    dense = DenseIndex(
        PassageVectors(encoder.passage_bytes(["purchase"]), (PURCHASE,)),
        {PURCHASE: "13-modda"},
        encoder,
    )
    lexical = Bm25Index({WAGES: "ish haqi"}, {WAGES: "253-modda"})

    hits = search_ranked(lexical, dense, "hybrid", "ish haqi", 2)

    assert [(hit.provision_version_id, hit.article_locator) for hit in hits] == [
        (PURCHASE, "13-modda"),
        (WAGES, "253-modda"),
    ]


def test_empty_dense_scope_skips_encoding_and_missing_act_raises() -> None:
    assert (
        DenseIndex(PassageVectors(b"", ()), {}, FakeEncoder()).search("wages", 1, journey="wages")
        == []
    )
    with pytest.raises(JourneyScopeUnavailable):
        DenseIndex(PassageVectors(b"", (PURCHASE,)), {PURCHASE: "13"}, FakeEncoder()).search(
            "wages", 1, journey="wages"
        )


def test_release_vectors_are_verified_even_in_bm25_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_to_load(*args: Any, **kwargs: Any) -> None:
        pytest.fail("BM25 must not load a model")

    monkeypatch.setattr("huquqim_ml.retrieval.release.BgeEncoder", fail_to_load)
    output = tmp_path / "index"
    manifest = build_indexes(RELEASE, output, dense_encoder=FakeEncoder())
    assert set(manifest["dense_indexes"]) == {"reviewed", "related"}
    assert manifest["dense_indexes"]["reviewed"]["revision"] == BGE_SPEC.revision
    assert load_index(output, "fixture-2026-01", "related").search("Fixture housing act §7")
    (output / "related.chunks.jsonl").write_bytes(b"bad")
    with pytest.raises(ValueError, match="dense vector checksum mismatch"):
        load_index(output, "fixture-2026-01", "related")

    base = tmp_path / "bm25"
    build_indexes(RELEASE, base)
    assert load_index(base, "fixture-2026-01", "related").retriever == "bm25"
    with pytest.raises(ValueError, match="vector-enabled"):
        load_index(base, "fixture-2026-01", "related", retriever="dense")


def test_weights_are_checked_before_import_and_load_stays_local(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    weight = tmp_path / "pytorch_model.bin"
    weight.write_bytes(b"test")
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("DISABLE_SAFETENSORS_CONVERSION", "false")
    imports: list[str] = []
    settings: dict[str, Any] = {}

    def transformer(path: str, **kwargs: Any) -> Any:
        settings.update(path=path, **kwargs)
        return SimpleNamespace(tokenizer=None)

    def imports_only(name: str) -> Any:
        imports.append(name)
        if name == "numpy":
            return SimpleNamespace()
        return SimpleNamespace(
            models=SimpleNamespace(
                Transformer=transformer, Pooling=lambda *a, **kw: None, Normalize=lambda: None
            ),
            SentenceTransformer=lambda **kwargs: None,
        )

    monkeypatch.setattr("huquqim_ml.retrieval.dense.import_module", imports_only)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        BgeEncoder(tmp_path)
    assert imports == []
    monkeypatch.setattr("huquqim_ml.retrieval.dense.BGE_WEIGHTS_SHA256", sha256_hex(b"test"))
    BgeEncoder(tmp_path)
    assert imports == ["sentence_transformers", "numpy"]
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["DISABLE_SAFETENSORS_CONVERSION"] == "true"
    assert settings["path"] == str(tmp_path.resolve())
    for field in ("model_args", "tokenizer_args", "config_args"):
        assert settings[field]["local_files_only"] is True
        assert settings[field]["trust_remote_code"] is False
    assert settings["model_args"]["use_safetensors"] is False
    assert settings["model_args"]["weights_only"] is True
