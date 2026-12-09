"""Check the comparison command without loading model weights."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from experiments import retrieval_comparison


def test_comparison_writes_all_three_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in (
        retrieval_comparison.CORPUS,
        retrieval_comparison.ENCODER,
        retrieval_comparison.RERANKER,
        "vectors/broad-release-index-v1",
    ):
        (tmp_path / name).mkdir(parents=True)
    questions = tmp_path / "evaluation/general-domains-v1.jsonl"
    questions.parent.mkdir()
    questions.write_text("fixture")

    cases: list[dict[str, Any]] = [{} for _ in range(39)]
    row = SimpleNamespace(
        evidence_groups=[["p"]],
        required_provisions=[],
        benchmark={"input_locale": "ru", "family_id": "family"},
        covered_at={1: True, 5: True, 20: True},
    )
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(retrieval_comparison, "load_cases", lambda _: (cases, "a" * 64))
    monkeypatch.setattr(
        retrieval_comparison, "source_revision", lambda _: {"commit": "a", "dirty": True}
    )
    monkeypatch.setattr(retrieval_comparison, "CrossEncoderReranker", lambda *_: object())

    def fake_evaluate(*args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs)
        return SimpleNamespace(
            results=[row] * 39,
            corpus_manifest_sha256="b" * 64,
            vector_manifest_sha256="c" * 64,
            retrieval_revision="test",
            journey_scope="predicted",
        )

    monkeypatch.setattr(retrieval_comparison, "evaluate", fake_evaluate)
    monkeypatch.setattr(sys, "argv", ["comparison", "--data-root", str(tmp_path)])
    retrieval_comparison.main()

    output = next(tmp_path.glob("retrieval-parity-*"))
    records = [
        json.loads((output / f"{name}.json").read_text())
        for name in ("bm25", "hybrid", "hybrid-rerank30")
    ]
    assert [record["setup"] for record in records] == ["bm25", "hybrid", "hybrid-rerank30"]
    assert all(record["coverage"]["all"]["cases"] == 39 for record in records)
    assert all(record["coverage"]["locale.ru"]["top_20"] == 39 for record in records)
    assert [call["retriever"] for call in calls] == ["bm25", "hybrid", "hybrid"]
    assert calls[0]["reranker"] is None and calls[2]["reranker"] is not None
    assert "Results directory:" in capsys.readouterr().out
