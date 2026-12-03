import copy
import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft7Validator

from huquqim_ml.common.text import excerpt
from huquqim_ml.contracts import definition
from huquqim_ml.corpus import prepare_corpus
from huquqim_ml.generate import build_request, passage_from_provision, read_provisions
from huquqim_ml.retrieval import Bm25Index, Hit
from tests.factories import article, snapshot

FIXTURE = json.loads(
    (Path(__file__).parent.parent / "fixtures" / "generate_example.json").read_text("utf-8")
)
PADDING = " Bu qator faqat test uchun yozilgan va huquqiy manba emas."


@pytest.fixture(scope="module")
def request_validator() -> Draft7Validator:
    return Draft7Validator(definition("generate", "GenerateRequest"))


@pytest.fixture(scope="module")
def response_validator() -> Draft7Validator:
    return Draft7Validator(definition("generate", "GenerateResponse"))


def errors(validator: Draft7Validator, instance: Any) -> list[str]:
    return [error.message for error in validator.iter_errors(instance)]


def test_cross_team_fixture_matches_the_contract(
    request_validator: Draft7Validator, response_validator: Draft7Validator
) -> None:
    assert errors(request_validator, FIXTURE["request"]) == []
    assert errors(response_validator, FIXTURE["response"]) == []


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda r: r["passages"].clear(), "no passages"),
        (lambda r: r["passages"].extend(r["passages"] * 8), "more than 8 passages"),
        (lambda r: r.update(locale="en"), "unsupported locale"),
        (lambda r: r.update(top_k=5), "field outside the contract"),
        (lambda r: r.update(question="   "), "blank question"),
    ],
)
def test_request_contract_rejects(
    request_validator: Draft7Validator, change: Any, reason: str
) -> None:
    request = copy.deepcopy(FIXTURE["request"])
    change(request)
    assert errors(request_validator, request), reason


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda r: r["claims"][0]["citations"].clear(), "claim without a citation"),
        (lambda r: r["claims"][0]["citations"][0].update(quote="qisqa"), "quote under 10 chars"),
        (lambda r: r.update(risk_flags=["deadline", "deadline"]), "repeated risk flag"),
        (lambda r: r.update(risk_flags=["unknown"]), "unknown risk flag"),
        (lambda r: r.pop("abstain"), "missing abstain"),
    ],
)
def test_response_contract_rejects(
    response_validator: Draft7Validator, change: Any, reason: str
) -> None:
    response = copy.deepcopy(FIXTURE["response"])
    change(response)
    assert errors(response_validator, response), reason


def wage_corpus(tmp_path: Path) -> Path:
    corpus = tmp_path / "corpus"
    prepare_corpus(
        snapshot(
            article(10, "153", text="Ish haqi har oyda to'lanadi." + PADDING),
            article(11, "154", text="Mehnat ta'tili har yili beriladi." + PADDING),
        ),
        corpus,
    )
    return corpus


def test_builds_a_valid_request_from_bm25_hits(
    tmp_path: Path, request_validator: Draft7Validator
) -> None:
    corpus = wage_corpus(tmp_path)
    question = "Ish haqi qachon to'lanadi?"
    hits = Bm25Index.from_corpus(corpus).search(question)

    request = build_request(
        request_id="r1",
        release_id="dev",
        question=question,
        locale="uz_latn",
        domain="wages",
        provisions=read_provisions(corpus),
        hits=hits,
    )

    assert errors(request_validator, request) == []
    assert request["passages"][0]["provision_version_id"] == "lexuz:-6257288:uz_latn:0:153"
    assert request["passages"][0]["locator"] == "153-modda"
    assert request["passages"][0]["text"] == "Ish haqi har oyda to'lanadi." + PADDING


def test_build_request_keeps_rank_order(tmp_path: Path) -> None:
    corpus = wage_corpus(tmp_path)
    second = Hit(2, "lexuz:-6257288:uz_latn:0:153", "153-modda", 1.0)
    first = Hit(1, "lexuz:-6257288:uz_latn:0:154", "154-modda", 2.0)

    request = build_request(
        request_id="r1",
        release_id="dev",
        question="savol",
        locale="uz_latn",
        domain="wages",
        provisions=read_provisions(corpus),
        hits=[second, first],
    )

    assert [p["locator"] for p in request["passages"]] == ["154-modda", "153-modda"]


@pytest.mark.parametrize(
    ("hits", "question", "message"),
    [
        ([], "savol", "at least one passage"),
        ([Hit(1, "lexuz:other", "1-modda", 1.0)], "savol", "not in the corpus"),
        ([Hit(i, "x", "", 1.0) for i in range(1, 10)], "savol", "at most 8"),
        ([Hit(1, "x", "", 1.0)], "   ", "question is empty"),
    ],
)
def test_build_request_rejects(
    tmp_path: Path, hits: list[Hit], question: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        build_request(
            request_id="r1",
            release_id="dev",
            question=question,
            locale="uz_latn",
            domain="wages",
            provisions=read_provisions(wage_corpus(tmp_path)),
            hits=hits,
        )


def test_rejects_a_passage_longer_than_the_contract_allows(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    prepare_corpus(snapshot(article(10, "153", text="Uzun matn. " * 600)), corpus)
    (provision,) = read_provisions(corpus).values()

    with pytest.raises(ValueError, match="exceeds 6000 characters"):
        passage_from_provision(provision)


def test_an_overlong_provision_is_sent_as_its_best_matching_exact_excerpt() -> None:
    filler = "".join(f"{n}. Soliq stavkasi bo'yicha umumiy qoida.\n" for n in range(300))
    target = "Chet el fuqarosi vaqtincha ro'yxatdan o'tishi shart.\n"
    text = filler + target + filler

    piece = excerpt(text, "chet el fuqarosi ro'yxatdan o'tishi kerakmi", 6000)

    assert len(piece) <= 6000
    assert piece in text
    assert target.strip() in piece


def test_an_excerpt_cuts_a_single_huge_line_at_sentence_ends() -> None:
    text = " ".join(f"Gap {n} haqida qoida." for n in range(2000)) + " Kerakli shart bor."

    piece = excerpt(text, "kerakli shart", 1000)

    assert len(piece) <= 1000 and piece in text and piece.endswith("Kerakli shart bor.")
