import json
from pathlib import Path

import pytest

from huquqim_ml.corpus import prepare_corpus
from huquqim_ml.evaluation import evaluate, summarize
from huquqim_ml.generate import read_provisions
from huquqim_ml.retrieval import Hit
from huquqim_ml.retrieval.rerank import CrossEncoderReranker, rerank
from tests.factories import article, snapshot

WAGE = "lexuz:-6257288:uz_latn:0:153"
LEAVE = "lexuz:-6257288:uz_latn:0:154"


class KeywordReranker:
    """Scores a candidate by whether it contains a keyword; records what it was shown."""

    def __init__(self, keyword: str) -> None:
        self.keyword = keyword
        self.seen: list[list[str]] = []

    def scores(self, question: str, texts: list[str]) -> list[float]:
        self.seen.append(texts)
        return [1.0 if self.keyword in text else 0.0 for text in texts]


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    directory = tmp_path / "corpus"
    prepare_corpus(
        snapshot(
            article(10, "153", text="Ish haqi har oyda to'lanadi. " + "Umumiy qoida. " * 200),
            article(11, "154", text="Mehnat ta'tili har yili beriladi, ish haqi saqlanadi."),
        ),
        directory,
    )
    return directory


def test_rerank_reorders_by_score_and_keeps_rank_on_ties(corpus: Path) -> None:
    provisions = read_provisions(corpus)
    hits = [Hit(1, LEAVE, "154-modda", 2.0), Hit(2, WAGE, "153-modda", 1.0)]
    reranker = KeywordReranker("oyda")

    ranked = rerank(hits, "ish haqi qachon", provisions, reranker)

    assert [(h.rank, h.provision_version_id) for h in ranked] == [(1, WAGE), (2, LEAVE)]
    shown = reranker.seen[0]
    assert shown[1].startswith(f"{provisions[WAGE]['act_title']}, 153-modda. ")
    assert len(shown[1]) < 1700  # long article scored on an excerpt
    tie = rerank(hits, "x", provisions, KeywordReranker("nothing"))
    assert [h.provision_version_id for h in tie] == [LEAVE, WAGE]


def test_evaluation_scores_coverage_on_the_reranked_order(corpus: Path) -> None:
    cases = [
        {
            "id": "wage",
            "question": "ish haqi",
            "locale": "uz_latn",
            "domain": "wages",
            "required_provisions": [WAGE],
            "expected_outcome": "answer",
            "reviewed_by": "test-reviewer",
        }
    ]
    plain = evaluate(corpus, cases, top_k=1)  # type: ignore[arg-type]
    reranked = evaluate(
        corpus,
        cases,  # type: ignore[arg-type]
        top_k=1,
        reranker=KeywordReranker("oyda"),
        rerank_depth=5,
    )

    assert plain.results[0].retrieved == [LEAVE]
    assert reranked.results[0].retrieved == [WAGE]
    assert summarize(reranked.results)["retrieval"]["coverage@1"]["value"] == 1.0


def test_the_reranker_loads_only_its_pinned_weights(tmp_path: Path) -> None:
    (tmp_path / "model.safetensors").write_bytes(b"other")

    with pytest.raises(ValueError, match="reranker model.safetensors SHA-256 mismatch"):
        CrossEncoderReranker(tmp_path)


def test_cli_records_the_reranker_in_lineage(
    corpus: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from huquqim_ml import cli

    monkeypatch.setattr(cli, "CrossEncoderReranker", lambda *a, **k: KeywordReranker("oyda"))
    cases = tmp_path / "cases.jsonl"
    cases.write_text(
        json.dumps(
            {
                "id": "wage",
                "question": "ish haqi",
                "locale": "uz_latn",
                "domain": "wages",
                "required_provisions": [WAGE],
                "expected_outcome": "answer",
                "reviewed_by": "test-reviewer",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    args = ["evaluate", str(corpus), str(cases), str(tmp_path / "out"), "--retrieval-only"]

    cli.main([*args, "--top-k", "1", "--rerank-model-dir", str(tmp_path)])

    report = json.loads(capsys.readouterr().out)
    assert report["lineage"]["retrieval"]["rerank"]["depth"] == 30
    assert report["summary"]["retrieval"]["coverage@1"]["value"] == 1.0
