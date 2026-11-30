import pytest

from huquqim_ml.retrieval import ANALYZERS, Bm25Index
from huquqim_ml.retrieval.analyzers import prefix5, strip_suffixes, term_function


@pytest.mark.parametrize(
    ("word", "stem"),
    [
        ("haqi", "haq"),
        ("haqini", "haq"),
        ("haqiga", "haq"),
        ("muddatda", "muddat"),
        ("muddatlari", "muddat"),
        ("kunlari", "kun"),
        ("shartnomasida", "shartnoma"),
        ("xodimlarga", "xodim"),  # not cut down to "xod"
        ("xodimning", "xodim"),
        ("ish", "ish"),  # too short to strip
        ("haqimni", "haqim"),  # first-person "-im" is deliberately kept
    ],
)
def test_suffix_stripping(word: str, stem: str) -> None:
    assert strip_suffixes(word) == stem


def test_prefix5_keeps_short_words() -> None:
    assert [prefix5(w) for w in ("muddatda", "muddatlari", "ish")] == ["mudda", "mudda", "ish"]


def test_unknown_analyzer_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown analyzer 'porter'"):
        term_function("porter")
    with pytest.raises(ValueError, match="unknown analyzer"):
        Bm25Index({"a": "ish haqi"}, analyzer="porter")


DOCUMENTS = {
    "deadline": "Xodimlarga ish haqi toʻlash muddatlari jamoa shartnomasida belgilanadi.",
    "leave": "Mehnat taʼtili har yili beriladi.",
}


def test_exact_misses_an_inflected_question_that_stemmers_find() -> None:
    question = "ish haqini to'lash muddatda"

    results = {
        analyzer: [
            hit.provision_version_id
            for hit in Bm25Index(DOCUMENTS, analyzer=analyzer).search(question)
        ]
        for analyzer in ANALYZERS
    }

    assert results["exact"] == ["deadline"]  # only "ish" and "to'lash" match exactly
    assert results["suffix"] == ["deadline"]
    assert results["prefix5"] == ["deadline"]
    exact_score = Bm25Index(DOCUMENTS).search(question)[0].score
    suffix_score = Bm25Index(DOCUMENTS, analyzer="suffix").search(question)[0].score
    assert suffix_score > exact_score  # haqini~haqi and muddatda~muddatlari now count


def test_stemming_can_match_a_question_that_exact_forms_reject() -> None:
    question = "taʼtilda"

    assert Bm25Index(DOCUMENTS).search(question) == []
    assert [
        h.provision_version_id for h in Bm25Index(DOCUMENTS, analyzer="suffix").search(question)
    ] == ["leave"]


def test_index_records_its_analyzer() -> None:
    assert Bm25Index(DOCUMENTS).analyzer == "exact"
    assert Bm25Index(DOCUMENTS, analyzer="prefix5").analyzer == "prefix5"
