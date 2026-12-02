from pathlib import Path

import pytest

from experiments.retrieval_dense import rank_dense_batch, rank_passages
from huquqim_ml.common.io import json_lines
from tests.retrieval.test_vocabulary_experiment import FakeEncoder, _fake_embedding_stack

WAGE = "lexuz:-6257288:uz_latn:0:253"
PURCHASE = "lexuz:-4704:uz_latn:0:13"
OTHER = "lexuz:-180552:uz_latn:0:1142"


def test_dense_scope_filters_before_top_k_after_chunk_deduplication() -> None:
    ids = [PURCHASE, OTHER, WAGE, WAGE]
    scores = [0.9, 0.8, 0.2, 0.6]
    assert rank_passages(ids, scores, 1) == [PURCHASE]
    assert rank_passages(ids, scores, 1, journey="wages") == [WAGE]
    for journey in (None, "mixed", "unknown", "other"):
        assert rank_passages(ids, scores, 3, journey=journey) == [PURCHASE, OTHER, WAGE]
    with pytest.raises(ValueError, match="purchase.*-4704"):
        rank_passages([WAGE], [0.1], 1, journey="purchase")


def test_dense_batch_shares_embeddings_for_full_and_scoped_rankings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "search.jsonl").write_bytes(
        json_lines(
            {"provision_version_id": pid, "search_text": "Sinov matni"} for pid in (PURCHASE, WAGE)
        )
    )
    fake = FakeEncoder(None)
    loads = _fake_embedding_stack(monkeypatch, fake)
    result = rank_dense_batch(tmp_path, ["Savol", "Boshqa?"], "cpu", 1, journeys=["wages", "mixed"])
    assert result.full_corpus == [[PURCHASE], [PURCHASE]]
    assert result.scoped == [[WAGE], [PURCHASE]]
    assert len(loads) == 1 and len(fake.calls) == 2
