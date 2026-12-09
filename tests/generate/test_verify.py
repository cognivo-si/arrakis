import copy
import json
from pathlib import Path
from typing import Any, cast

import pytest

from huquqim_ml.generate import GenerateRequest, verify_response

FIXTURE = json.loads(
    (Path(__file__).parent.parent / "fixtures" / "generate_example.json").read_text("utf-8")
)
REQUEST = cast(GenerateRequest, FIXTURE["request"])
PASSAGE_ID = "fixture-P3-v1"
GOOD_QUOTE = "ijarachini kamida bir oy oldin yozma ogohlantiradi"


def response(*claims: dict[str, Any], **changes: Any) -> dict[str, Any]:
    reply: dict[str, Any] = copy.deepcopy(FIXTURE["response"])
    if claims:
        reply["claims"] = list(claims)
    return reply | changes


def claim(*quotes: str, passage: str = PASSAGE_ID) -> dict[str, Any]:
    return {
        "text": "Sinov da'vosi.",
        "citations": [{"provision_version_id": passage, "quote": q} for q in quotes],
    }


def test_drops_the_fabricated_fixture_claim_and_keeps_the_supported_one() -> None:
    result = verify_response(REQUEST, FIXTURE["response"])

    assert result.outcome == "answer"
    assert [c.text for c in result.claims] == [FIXTURE["response"]["claims"][0]["text"]]
    assert result.claims[0].citations[0].locator == "Fixture §7"
    assert result.dropped == {"quote_not_found": 1}


def test_accepts_raw_json_text() -> None:
    result = verify_response(REQUEST, json.dumps(FIXTURE["response"], ensure_ascii=False))

    assert result.outcome == "answer"
    assert len(result.claims) == 1


def test_whitespace_differences_are_tolerated() -> None:
    spaced = "ijarachini   kamida\nbir oy\toldin yozma ogohlantiradi"

    result = verify_response(REQUEST, response(claim(spaced)))

    assert result.outcome == "answer"
    assert result.claims[0].citations[0].quote == GOOD_QUOTE


@pytest.mark.parametrize(
    ("quote", "reason"),
    [
        ("IJARACHINI kamida bir oy oldin", "case"),
        ("ijarachini kamida bir oy oldin og'zaki ogohlantiradi", "changed word"),
        ("ijarachini, kamida bir oy oldin yozma ogohlantiradi", "added punctuation"),
    ],
)
def test_anything_beyond_whitespace_must_match_exactly(quote: str, reason: str) -> None:
    result = verify_response(REQUEST, response(claim(quote)))

    assert result.outcome == "limited", reason
    assert result.dropped == {"quote_not_found": 1}


def test_one_bad_citation_drops_the_whole_claim() -> None:
    result = verify_response(REQUEST, response(claim(GOOD_QUOTE, "ijarachiga jarima to'laydi")))

    assert result.outcome == "limited"
    assert result.claims == ()
    assert result.dropped == {"quote_not_found": 1}


def test_rejects_a_passage_that_was_not_sent() -> None:
    result = verify_response(REQUEST, response(claim(GOOD_QUOTE, passage="other-P9-v1")))

    assert result.dropped == {"unknown_passage": 1}
    assert result.outcome == "limited"


def test_rejects_a_quote_that_is_short_after_squashing_whitespace() -> None:
    result = verify_response(REQUEST, response(claim("kamida      ")))

    assert result.dropped == {"short_quote": 1}


def test_abstention_returns_no_claims() -> None:
    result = verify_response(REQUEST, response(abstain=True))

    assert result.outcome == "limited"
    assert result.abstained is True
    assert result.claims == ()


def test_any_risk_flag_routes_to_professional_help() -> None:
    result = verify_response(REQUEST, response(risk_flags=["court", "deadline"]))

    assert result.outcome == "professional_help"
    assert result.risk_flags == ("court", "deadline")
    # The referral keeps the claims that passed verification beside it.
    assert len(result.claims) == 1


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        ("not json {", "invalid_json"),
        ('["a list"]', "schema"),
        (response(extra="field"), "schema"),
        (response(request_id="someone-else"), "request_id_mismatch"),
    ],
)
def test_invalid_output_counts_as_abstention(reply: Any, reason: str) -> None:
    result = verify_response(REQUEST, reply)

    assert (result.outcome, result.abstained, result.invalid) == ("limited", True, reason)
    assert result.claims == ()


def test_counts_an_apostrophe_only_mismatch_separately_but_still_drops_it() -> None:
    request = copy.deepcopy(REQUEST)
    request["passages"][0]["text"] = "SINTETIK MATN. Ish haqini toʻlash muddati har oyning oxiri."
    reply = response(claim("Ish haqini to'lash muddati"), claim("Ish haqini TOʻLASH muddati"))

    result = verify_response(request, reply)

    assert result.outcome == "limited"
    assert result.dropped == {"apostrophe_mismatch": 1, "quote_not_found": 1}


def worded(text: str, quote: str = GOOD_QUOTE) -> dict[str, Any]:
    return claim(quote) | {"text": text}


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("Ijarachi kamida 3 oy oldin ogohlantiriladi.", "unsupported_number"),
        ("Ijarachi 1,5 oy oldin ogohlantiriladi.", "unsupported_number"),
        ("Ijarachi albatta bir oy oldin ogohlantiriladi.", "unsupported_certainty"),
        ("Вы выиграете: арендатора предупреждают за месяц.", "unsupported_certainty"),
    ],
)
def test_a_claim_may_not_add_numbers_or_certainty_its_quotes_lack(text: str, reason: str) -> None:
    result = verify_response(REQUEST, response(worded(text)))

    assert result.dropped == {reason: 1}
    assert result.outcome == "limited"


def test_numbers_in_a_cited_locator_and_words_in_the_quote_are_allowed() -> None:
    request = copy.deepcopy(FIXTURE["request"])
    passage = request["passages"][0]
    passage["locator"] = "7-modda"
    passage["text"] += " Huquqlar albatta kafolatlanadi."
    texts = [
        "7-moddaga ko'ra ijarachi bir oy oldin ogohlantiriladi.",
        "Huquqlar albatta kafolatlanadi deb yozilgan.",
    ]
    quotes = [GOOD_QUOTE, "Huquqlar albatta kafolatlanadi"]

    result = verify_response(
        cast(GenerateRequest, request),
        response(*(worded(text, quote) for text, quote in zip(texts, quotes, strict=True))),
    )

    assert result.dropped == {}
    assert len(result.claims) == 2


@pytest.mark.parametrize(
    ("quote_words", "claim", "kept"),
    [
        ("uch kun ichida", "3 kun ichida", True),
        ("uchinchi shaxs", "3-shaxs", True),
        ("o'n besh kun", "15 kun", True),
        ("в течение трёх дней", "в течение 3 дней", True),
        ("uchun beriladi", "3 marta beriladi", False),
        ("uch kun ichida", "4 kun ichida", False),
    ],
)
def test_number_words_in_a_quote_support_the_same_digits(
    quote_words: str, claim: str, kept: bool
) -> None:
    request = copy.deepcopy(FIXTURE["request"])
    request["passages"][0]["text"] += f" Qoida: {quote_words} amal qiladi."
    reply = response(worded(claim, f"Qoida: {quote_words} amal qiladi"))

    result = verify_response(cast(GenerateRequest, request), reply)

    assert (len(result.claims) == 1) is kept
