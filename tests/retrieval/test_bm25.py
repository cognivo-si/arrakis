import math
from pathlib import Path

import pytest

from huquqim_ml.common.language import detect_input_language
from huquqim_ml.corpus import prepare_corpus
from huquqim_ml.retrieval import Bm25Index, tokenize
from tests.factories import article, snapshot

PADDING = " Bu qator faqat test uchun yozilgan va huquqiy manba emas."


def test_tokenize_keeps_apostrophe_words_and_splits_locators() -> None:
    assert tokenize("153-modda. Ish haqini TOʻLASH muddati") == [
        "153",
        "modda",
        "ish",
        "haqini",
        "to'lash",
        "muddati",
    ]


def test_score_matches_the_bm25_formula() -> None:
    # N=2, the term is in one document of average length: score = idf = ln 2.
    index = Bm25Index({"a": "ish haqi", "b": "mehnat shartnomasi"})

    (hit,) = index.search("haqi")
    assert hit.provision_version_id == "a"
    assert hit.score == round(math.log(2), 6)
    (unrounded,) = index.search("haqi", round_scores=False)
    assert unrounded.provision_version_id == hit.provision_version_id
    assert unrounded.score == math.log(2)


def test_rare_terms_outrank_common_ones() -> None:
    index = Bm25Index(
        {
            "common": "mehnat mehnat shartnoma",
            "rare": "mehnat ta'til",
            "other": "mehnat kodeksi",
        }
    )

    assert [hit.provision_version_id for hit in index.search("mehnat ta'til")][0] == "rare"


def test_apostrophe_variants_in_the_question_still_match() -> None:
    index = Bm25Index({"a": "ish haqini to'lash", "b": "mehnat shartnomasi"})

    for question in ("toʻlash", "to‘lash", "to’lash", "TO`LASH"):
        assert [hit.provision_version_id for hit in index.search(question)] == ["a"]


@pytest.mark.parametrize(
    ("cyrillic", "expected"),
    [
        ("Шўрсув чақалоқ ғалла ҳужжат", ["sho'rsuv", "chaqaloq", "g'alla", "hujjat"]),
        ("Ёшлик Юзқудуқ Янгиарик", ["yoshlik", "yuzquduq", "yangiarik"]),
        ("Етимоғ бер поезд съезд судочье", ["yetimog", "ber", "poyezd", "s'yezd", "sudoch'ye"]),
        ("Цирк эълон", ["tsirk", "e'lon"]),
    ],
)
def test_tokenize_transliterates_uzbek(cyrillic: str, expected: list[str]) -> None:
    assert tokenize(cyrillic, transliterate=True) == expected


def test_search_transliterates_uzbek_queries_and_preserves_russian_search() -> None:
    index = Bm25Index({"wages": "ish haqi toʻlash", "russian": "зарплата", "salary": "maosh"})

    expected = index.search("ish haqi toʻlash")
    assert expected
    assert index.search("иш ҳақи тўлаш") == expected
    assert index.search("ish ҳақи тўлаш") == expected
    assert index.search("иш ҳақи ту\u0306лаш") == expected
    assert [hit.provision_version_id for hit in index.search("Маош", input_locale="uz_cyrl")] == [
        "salary"
    ]
    assert [hit.provision_version_id for hit in index.search("зарплата")] == ["russian"]
    assert [hit.provision_version_id for hit in index.search("зарплата қ")] == ["russian"]
    assert index.search("maosh", input_locale="uz_latn")


def test_unlabeled_queries_distinguish_uzbek_and_russian_cyrillic() -> None:
    uzbek = "Октябр ойлигимнинг ярмини олдим."
    latin = "Oktabr oyligimning yarmini oldim."
    russian = "Мы купили телефон в магазине."
    index = Bm25Index(
        {"wages": latin, "russian": russian, "latin-terms": "kupili telefon magazine"}
    )

    # The existing я → ya conversion gives Oktyabr for this Cyrillic spelling.
    expected = index.search("Oktyabr oyligimning yarmini oldim.")
    assert expected and index.search(uzbek) == expected
    assert index.search(uzbek, input_locale="uz_cyrl") == expected
    assert index.search(uzbek, input_locale="uz_latn") == []
    assert index.search(uzbek, input_locale="ru") == []
    assert [hit.provision_version_id for hit in index.search(russian)] == ["russian"]


def test_inferred_language_does_not_change_unlabeled_document_tokens() -> None:
    cyrillic = "Октябр ойлигимнинг ярмини олдим."
    index = Bm25Index({"original": cyrillic})

    assert index.search("Oktabr oyligimning yarmini oldim.") == []
    assert [hit.provision_version_id for hit in index.search(cyrillic)] == ["original"]


def test_uncertain_cyrillic_tries_latin_then_retries_original_tokens() -> None:
    query = "Манзил"
    assert detect_input_language(query)["uncertain"]
    mixed_index = Bm25Index({"latin": "manzil", "original": "манзил"})
    original_index = Bm25Index({"original": "манзил"})

    assert [hit.provision_version_id for hit in mixed_index.search(query)] == ["latin"]
    assert [hit.provision_version_id for hit in original_index.search(query)] == ["original"]


def test_no_shared_terms_returns_nothing() -> None:
    index = Bm25Index({"a": "ish haqi"})

    assert index.search("soliq imtiyozi") == []
    assert index.search("   ") == []


def test_ties_are_ordered_by_provision_id_and_cut_at_top_k() -> None:
    index = Bm25Index({pid: "ish haqi" for pid in ("c", "a", "b")})

    hits = index.search("ish", top_k=2)
    assert [(hit.rank, hit.provision_version_id) for hit in hits] == [(1, "a"), (2, "b")]


def test_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError, match="empty corpus"):
        Bm25Index({})
    with pytest.raises(ValueError, match="top_k"):
        Bm25Index({"a": "ish"}).search("ish", top_k=0)


def test_indexes_a_verified_corpus(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    prepare_corpus(
        snapshot(
            article(10, "153", text="Ish haqi har oyda to'lanadi." + PADDING),
            article(11, "154", text="Mehnat ta'tili har yili beriladi." + PADDING),
        ),
        corpus,
    )

    index = Bm25Index.from_corpus(corpus)
    (top, *_) = index.search("ish haqi qachon to'lanadi")
    assert top.provision_version_id == "lexuz:-6257288:uz_latn:0:153"
    assert top.article_locator == "153-modda"
    assert index.corpus_manifest_sha256 is not None and len(index.corpus_manifest_sha256) == 64


def test_refuses_a_tampered_corpus(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    prepare_corpus(snapshot(), corpus)
    search = corpus / "search.jsonl"
    search.write_bytes(search.read_bytes().replace(b"modda", b"MODDA"))

    with pytest.raises(ValueError, match="hash mismatch"):
        Bm25Index.from_corpus(corpus)


def test_search_scopes_candidates_before_top_k() -> None:
    wage = "lexuz:-6257288:uz_latn:0:253"
    purchase = "lexuz:-4704:uz_latn:0:13"
    index = Bm25Index({wage: "telefon sozlandi", purchase: "telefon telefon kafolat"})

    assert index.search("telefon kafolat", top_k=1)[0].provision_version_id == purchase
    hits = index.search("telefon kafolat", top_k=1, journey="wages")
    assert [(hit.rank, hit.provision_version_id) for hit in hits] == [(1, wage)]
    assert (
        index.search("telefon kafolat", top_k=1, journey="purchase")[0].provision_version_id
        == purchase
    )
    for journey in (None, "mixed", "unknown", "other"):
        assert index.search("telefon kafolat", journey=journey) == index.search("telefon kafolat")


def test_missing_journey_act_is_distinct_from_no_matching_terms() -> None:
    wage = "lexuz:-6257288:uz_latn:0:253"
    index = Bm25Index({wage: "maosh"})

    assert index.search("kafolat", journey="wages") == []
    with pytest.raises(ValueError, match="purchase.*-4704"):
        index.search("kafolat", journey="purchase")


def test_scoped_search_retries_original_terms_inside_scope() -> None:
    wage = "lexuz:-6257288:uz_latn:0:253"
    purchase = "lexuz:-4704:uz_latn:0:13"
    index = Bm25Index({wage: "манзил", purchase: "manzil"})

    assert index.search("Манзил")[0].provision_version_id == purchase
    assert index.search("Манзил", journey="wages")[0].provision_version_id == wage
