from pathlib import Path
from typing import Any

import pytest

from experiments.retrieval_dense import passage_chunks, rank_passages, reciprocal_rank_fusion
from experiments.retrieval_vocabulary import expand_query, run_experiment
from huquqim_ml.common.io import json_lines
from huquqim_ml.corpus import prepare_corpus
from huquqim_ml.evaluation.benchmark import freeze_benchmark
from tests.evaluation.test_benchmark import WAGE, row
from tests.factories import article, snapshot

SYNONYMS = Path(__file__).resolve().parents[2] / "experiments" / "retrieval_synonyms.json"


def test_expansion_matches_complete_words_in_both_uzbek_scripts() -> None:
    rules = {"maoshimni": "ish haqi", "o'zgardi": "o'zgarish"}
    assert expand_query("MAOSHIMNI o‘zgardi", "uz_latn", rules) == ["ish haqi", "o'zgarish"]
    assert expand_query("Маошимни қачон беришади?", "uz_cyrl", rules) == ["ish haqi"]
    assert expand_query("nomaoshimni", "uz_latn", rules) == []
    assert expand_query("Маошимни", "ru", rules) == []


def test_experiment_scores_only_development_questions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = tmp_path / "corpus"
    prepare_corpus(
        snapshot(article(10, "153", text="Ish haqi miqdori haqida faqat sinov uchun matn." * 2)),
        corpus,
    )
    cases = tmp_path / "cases.jsonl"
    dev = row("development", "dev", [[WAGE]]) | {"question": "Maoshimni?"}
    cases.write_bytes(json_lines([dev, row("held-out", "test", [[WAGE]])]))
    benchmark = tmp_path / "benchmark"
    freeze_benchmark(corpus, cases, benchmark)

    def dense_rank(
        corpus_path: Path, questions: list[str], device: str, depth: int
    ) -> tuple[list[list[str]], dict[str, Any]]:
        assert corpus_path == corpus
        assert questions == ["Maoshimni?"]
        assert device == "cpu" and depth == 20
        return [[WAGE]], {"model": "synthetic"}

    monkeypatch.setattr("experiments.retrieval_vocabulary.e5_rankings", dense_rank)
    report = run_experiment(corpus, cases, benchmark, SYNONYMS, dense_device="cpu")

    assert report["split"] == "dev"
    assert report["synonyms_reviewed_by"] is None
    (result,) = report["cases"]
    assert result["id"] == "development"
    assert result["rankings"]["bm25"]["covered_at_5"] is False
    assert result["rankings"]["synonym_bm25"]["covered_at_5"] is True
    assert result["rankings"]["hybrid"]["retrieved"] == [WAGE]
    assert report["dense"]["model"] == "synthetic"


def test_dense_ranking_and_fusion_use_unique_provision_ids() -> None:
    ranked = rank_passages(["a", "b", "a", "c"], [0.2, 0.5, 0.8, 0.5], 3)
    assert ranked == ["a", "b", "c"]
    assert reciprocal_rank_fusion(["outside", "b", "a"], ranked) == ["a", "b", "outside", "c"]


def test_passage_chunks_cover_the_tail_with_overlap() -> None:
    text = "а" * 320 + "б" * 64 + "в" * 10
    offsets = [(position, position + 1) for position in range(len(text))]
    assert passage_chunks(text, offsets) == [text[:384], text[320:]]
    assert passage_chunks(text[:384], offsets[:384]) == [text[:384]]
