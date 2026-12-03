from pathlib import Path

from huquqim_ml.corpus import prepare_corpus
from huquqim_ml.evaluation import evaluate
from huquqim_ml.retrieval.glossary import GLOSSARY, expand_query
from tests.factories import article, snapshot

PADDING = " Bu qator faqat test uchun yozilgan va huquqiy manba emas."

WAGE = "lexuz:-6257288:uz_latn:0:153"


def test_everyday_words_gain_legal_terms_and_the_question_is_kept() -> None:
    assert expand_query("Maoshimni bermayapti") == "Maoshimni bermayapti\nish haqi to'lash"
    russian = expand_query("Мне не платят зарплату, хотят уволить")
    assert russian.startswith("Мне не платят зарплату, хотят уволить\n")
    assert "ish haqi to'lash" in russian and "mehnat shartnomasini bekor qilish" in russian


def test_apostrophes_are_folded_and_triggers_match_only_at_a_word_start() -> None:
    assert "ishdan bo'shatish" in expand_query("Meni ishdan boʻshatishdi")
    assert expand_query("Shoshilinch savol") == "Shoshilinch savol"
    assert expand_query("Bugun havo yaxshi") == "Bugun havo yaxshi"


def test_each_entry_is_added_once() -> None:
    expanded = expand_query("maosh oylik зарплата")
    assert expanded.count("ish haqi to'lash") == 1
    assert all(triggers and terms for triggers, terms in GLOSSARY)


def test_expansion_lets_bm25_reach_law_written_in_legal_words(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    prepare_corpus(
        snapshot(
            article(10, "153", text="Ish haqi har oyda to'lanadi." + PADDING),
            article(11, "154", text="Mehnat ta'tili har yili beriladi." + PADDING),
        ),
        corpus,
    )
    cases = [
        {
            "id": "ru",
            "question": "Когда должны платить зарплату?",
            "locale": "ru",
            "domain": "wages",
            "required_provisions": [WAGE],
            "expected_outcome": "answer",
            "reviewed_by": "test-reviewer",
        }
    ]

    plain = evaluate(corpus, cases, top_k=1)  # type: ignore[arg-type]
    expanded = evaluate(corpus, cases, top_k=1, query_expansion=True)  # type: ignore[arg-type]

    assert plain.results[0].retrieved == []
    assert expanded.results[0].retrieved == [WAGE]
