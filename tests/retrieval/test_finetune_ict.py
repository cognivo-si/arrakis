import random
from pathlib import Path
from typing import Any

import pytest

from experiments.finetune_ict import (
    batch_pairs,
    dev_summary,
    evaluate,
    legislation_rows,
    legislation_shards,
    question_rows,
    shingles,
)
from huquqim_ml.evaluation.cases import EvalCase

_PROBE = (
    "Ish haqi har oyda kamida bir marta toʻlanadi va xodimga oʻz vaqtida beriladi. "
    "Ish beruvchi toʻlov kunini mehnat shartnomasida belgilashi shart."
)


def _row(seq: int, text: str | None, **fields: object) -> dict[str, object]:
    return {"seq": seq, "lex_uz_doc": -1, "lang": "uz_latn", "kind": "point", "status": "Y"} | {
        "text": text,
        **fields,
    }


def _sentences(topic: str) -> str:
    return (
        f"Ushbu qoida {topic} boʻyicha barcha tashkilotlarga birdek tatbiq etiladi. "
        f"Vazirlik {topic} masalasida yillik hisobotni belgilangan muddatda tayyorlaydi."
    )


def test_shingles_match_across_uzbek_scripts_and_apostrophes() -> None:
    latin = "Ish haqi har oyda kamida bir marta toʻlanadi va xodimga beriladi"
    cyrillic = "Иш ҳақи ҳар ойда камида бир марта тўланади ва ходимга берилади"
    assert shingles(latin) == shingles(cyrillic)
    assert shingles("juda qisqa matn") == set()


def test_legislation_rows_explain_every_dropped_row() -> None:
    rows = [
        _row(1, _sentences("soliq")),
        _row(2, _sentences("soliq").upper()),
        _row(3, _sentences("bojxona"), status="R"),
        _row(4, _sentences("transport"), kind="document"),
        _row(5, "Bitta gap bor xolos va boshqa hech narsa yoʻq."),
        _row(6, "Kirish qismi. " + _PROBE),
        _row(7, _sentences("taʼlim")),
        _row(8, None),
    ]

    kept, counts = legislation_rows(rows, [_PROBE], [_sentences("taʼlim")], 5, 0)

    assert [row["provision_version_id"] for row in kept] == ["hub:uz_latn:-1:1"]
    assert counts == {
        "rows": 8,
        "duplicate_text": 2,
        "not_in_force_or_not_provision": 2,
        "fewer_than_two_sentences": 2,
        "overlaps_probe_or_evidence": 1,
        "kept": 1,
    }


def test_legislation_rows_drop_cyrillic_copies_of_probe_articles() -> None:
    cyrillic = (
        "Иш ҳақи ҳар ойда камида бир марта тўланади ва ходимга ўз вақтида берилади. "
        "Иш берувчи тўлов кунини меҳнат шартномасида белгилаши шарт."
    )
    kept, counts = legislation_rows([_row(1, cyrillic, lang="uz_cyrl")], [_PROBE], [], 5, 0)
    assert kept == []
    assert counts["overlaps_probe_or_evidence"] == 1


def test_legislation_rows_keep_a_bounded_reproducible_sample() -> None:
    rows = [_row(seq, _sentences(f"mavzu{seq}")) for seq in range(50)]

    kept, counts = legislation_rows(rows, [], [], 7, 3)
    again, _ = legislation_rows(rows, [], [], 7, 3)

    assert counts["kept"] == 50
    assert len(kept) == 7
    assert kept == again
    assert len({row["provision_version_id"] for row in kept}) == 7
    assert any(int(row["provision_version_id"].rsplit(":", 1)[1]) >= 7 for row in kept)


def test_legislation_shards_select_requested_splits(tmp_path: Path) -> None:
    for name in ("uz_latn-00000-of-00002", "uz_latn-00001-of-00002", "ru-00000-of-00001"):
        (tmp_path / f"{name}.parquet").touch()
    assert [path.name for path in legislation_shards(tmp_path, ["uz_latn"])] == [
        "uz_latn-00000-of-00002.parquet",
        "uz_latn-00001-of-00002.parquet",
    ]
    with pytest.raises(FileNotFoundError, match="uz_cyrl"):
        legislation_shards(tmp_path, ["uz_cyrl"])


def test_question_rows_attach_article_text_and_drop_evaluation_articles() -> None:
    pairs = [
        {"id": "q1", "question": "Yillik ta'til necha kun?", "provision_version_id": "a:217"},
        {"id": "q2", "question": "Oylik qachon?", "provision_version_id": "a:253"},
    ]
    texts = {"a:217": "Ta'til yigirma bir kun.", "a:253": "Ish haqi har yarim oyda."}

    rows, counts = question_rows(pairs, texts, {"a:253"})

    assert rows == [
        {
            "provision_version_id": "a:217",
            "source_text": "Ta'til yigirma bir kun.",
            "query": "Yillik ta'til necha kun?",
        }
    ]
    assert counts == {"pairs": 2, "dropped_evaluation_article": 1, "kept": 1}
    with pytest.raises(ValueError, match="unknown provision a:999"):
        question_rows([pairs[0] | {"provision_version_id": "a:999"}], texts, set())


def test_batch_pairs_keep_one_pair_per_provision() -> None:
    article = _sentences("soliq")
    rows = [
        {"provision_version_id": "a:1", "source_text": "Ish  Haqi.", "query": "Oylik qachon?"},
        {"provision_version_id": "a:1", "source_text": article},
        {"provision_version_id": "a:2", "source_text": article},
        {"provision_version_id": "a:3", "source_text": "Bitta gap."},
    ]

    pairs = batch_pairs(rows, random.Random(0), keep_probability=0.0)

    assert pairs[0] == ("Oylik qachon?", "ish haqi.")
    assert len(pairs) == 2
    assert pairs[1][0] in article


def test_dev_summary_counts_questions_with_all_evidence_in_reach() -> None:
    results: list[dict[str, Any]] = [
        {"evidence_group_ranks": [1]},
        {"evidence_group_ranks": [3, 12]},
        {"evidence_group_ranks": [None]},
        {"evidence_group_ranks": []},
    ]
    assert dev_summary(results) == {
        "answerable": 3,
        "all_evidence_top1": 1,
        "all_evidence_top5": 1,
        "all_evidence_top20": 2,
    }


class _FakeEncoder:
    """Rank by a fixed order, so evaluation bookkeeping can be checked without a model."""

    def __init__(self, order: list[str]) -> None:
        self.order = order

    def corpus(self, texts: list[tuple[str, str]]) -> tuple[list[str], None]:
        return [provision for provision, _ in texts], None

    def rankings(self, ids: list[str], corpus: None, questions: list[str]) -> list[list[str]]:
        return [self.order for _ in questions]


def test_evaluate_scores_probe_and_dev_questions() -> None:
    search_rows = [("a:1", "matn"), ("a:2", "matn"), ("a:3", "matn")]
    probe = [("a:2", "gap", "qolgan"), ("a:9", "gap", "qolgan")]
    cases: list[EvalCase] = [
        {
            "id": "c1",
            "question": "q",
            "benchmark": {
                "family_id": "wages",
                "input_locale": "uz_latn",
                "journey": "wages",
                "split": "dev",
            },
            "locale": "uz_latn",
            "domain": "wages",
            "expected_outcome": "limited",
            "reviewed_by": None,
            "evidence_groups": [["a:2"]],
        },
        {
            "id": "c2",
            "question": "q",
            "benchmark": {
                "family_id": "purchase",
                "input_locale": "uz_latn",
                "journey": "purchase",
                "split": "dev",
            },
            "locale": "uz_latn",
            "domain": "purchase",
            "expected_outcome": "limited",
            "reviewed_by": None,
            "evidence_groups": [["a:1"]],
        },
        {
            "id": "c3",
            "question": "q",
            "benchmark": {
                "family_id": "purchase",
                "input_locale": "uz_latn",
                "journey": "purchase",
                "split": "dev",
            },
            "locale": "uz_latn",
            "domain": "purchase",
            "expected_outcome": "limited",
            "reviewed_by": None,
            "evidence_groups": [],
        },
    ]

    result = evaluate(_FakeEncoder(["a:1", "a:2", "a:3"]), search_rows, probe, cases)

    assert result["probe"] == {
        "queries": 2,
        "recall@1": 0.0,
        "recall@5": 0.5,
        "recall@20": 0.5,
        "mrr@20": 0.25,
    }
    assert result["dev_cases"][0]["evidence_group_ranks"] == [2]
    assert result["dev_summary"] == {
        "answerable": 2,
        "all_evidence_top1": 1,
        "all_evidence_top5": 2,
        "all_evidence_top20": 2,
    }
    assert result["dev_summary_by_journey"] == {
        "wages": {
            "answerable": 1,
            "all_evidence_top1": 0,
            "all_evidence_top5": 1,
            "all_evidence_top20": 1,
        },
        "purchase": {
            "answerable": 1,
            "all_evidence_top1": 1,
            "all_evidence_top5": 1,
            "all_evidence_top20": 1,
        },
    }
