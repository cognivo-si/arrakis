from typing import Literal

import pytest

from huquqim_ml.analyze.turns import (
    ConfirmedFact,
    PendingQuestion,
    Scope,
    TurnInput,
    analyze_turn,
)

_PHONE: Scope = {"scope_id": "phone", "kind": "purchase_item"}
_FRIDGE: Scope = {"scope_id": "fridge", "kind": "purchase_item"}
_FROM_SHOP: ConfirmedFact = {"scope_id": "phone", "field": "seller_type", "value": "business"}


def _turn(
    question: str,
    *,
    scopes: list[Scope] | None = None,
    active: str | None = None,
    pending: PendingQuestion | None = None,
    confirmed: list[ConfirmedFact] | None = None,
) -> TurnInput:
    return {
        "turn_id": "t",
        "question": question,
        "answer_locale": "uz_latn",
        "scopes": [] if scopes is None else scopes,
        "active_scope_id": active,
        "pending_question": pending,
        "confirmed_facts": [] if confirmed is None else confirmed,
    }


def _facts(question: str, **context: object) -> list[tuple[str, object, str]]:
    result = analyze_turn(_turn(question, **context))  # type: ignore[arg-type]
    return [
        (fact["field"], fact["value"], question[fact["start"] : fact["end"]])
        for fact in result["fact_proposals"]
    ]


@pytest.mark.parametrize(
    ("question", "days", "evidence"),
    [
        ("Kir yuvish mashinasi bir haftada buzildi.", 7, "bir haftada"),
        ("O'n besh kundan keyin nosoz bo'lib qoldi.", 15, "O'n besh kundan keyin"),
        ("3 kun o'tib ishlamay qoldi.", 3, "3 kun o'tib"),
        ("Через неделю телефон сломался.", 7, "Через неделю"),
        ("Холодильник сломался пять дней спустя.", 5, "пять дней спустя"),
        ("Музлаткич икки ҳафтадан кейин бузилди.", 14, "икки ҳафтадан кейин"),
    ],
)
def test_days_after_purchase_in_three_scripts(question: str, days: int, evidence: str) -> None:
    facts = _facts(question)
    assert ("days_after_purchase", days, evidence) in facts
    assert any(field == "defect_reported" for field, _, _ in facts)


@pytest.mark.parametrize(
    "question",
    [
        "Bir oydan keyin buzildi.",
        "Uch kundan beri ishlamayapti.",
        "Уже три дня не работает.",
    ],
)
def test_months_and_ongoing_durations_are_not_days_after_purchase(question: str) -> None:
    facts = _facts(question)
    assert [field for field, _, _ in facts] == ["defect_reported"]


@pytest.mark.parametrize(
    "question",
    ["Telefon buzilmadi.", "Nuqsoni yo'q, shunchaki yoqmadi.", "Телефон не сломался."],
)
def test_negated_defects_are_not_reported(question: str) -> None:
    assert all(field != "defect_reported" for field, _, _ in _facts(question))


@pytest.mark.parametrize(
    ("reply", "field", "value"),
    [
        ("Ha.", "defect_reported", "yes"),
        ("Yo'q", "defect_reported", "no"),
        ("Нет.", "defect_reported", "no"),
        ("2", "days_after_purchase", 2),
        ("ikki kun", "days_after_purchase", 2),
        ("через неделю", "days_after_purchase", 7),
        ("Tanishimdan.", "seller_type", "private"),
        ("С рук.", "seller_type", "private"),
        ("bilmayman", "seller_type", "unknown"),
    ],
)
def test_short_replies_answer_the_pending_purchase_field(
    reply: str,
    field: Literal["defect_reported", "days_after_purchase", "seller_type"],
    value: object,
) -> None:
    pending: PendingQuestion = {"question_id": "q", "field": field, "scope_id": "phone"}
    result = analyze_turn(_turn(reply, scopes=[_PHONE], active="phone", pending=pending))
    assert result["journey"] == "purchase"
    (fact,) = result["fact_proposals"]
    assert (fact["field"], fact["value"], fact["scope_id"], fact["kind"]) == (
        field,
        value,
        "phone",
        "answer_to_pending",
    )


def test_marketplace_seller_is_left_for_go_to_ask() -> None:
    pending: PendingQuestion = {"question_id": "q", "field": "seller_type", "scope_id": "phone"}
    result = analyze_turn(_turn("OLX orqali.", scopes=[_PHONE], pending=pending))
    assert result["fact_proposals"] == []


def test_restating_a_confirmed_seller_proposes_nothing_and_a_change_is_a_correction() -> None:
    context = {"scopes": [_PHONE], "active": "phone", "confirmed": [_FROM_SHOP]}
    assert _facts("Do'kondan oldim.", **context) == []
    assert _facts("Yo'q, aslida bir tanishimdan oldim.", **context) == [
        ("seller_type", "private", "bir tanishimdan")
    ]
    result = analyze_turn(
        _turn(
            "Yo'q, aslida bir tanishimdan oldim.",
            scopes=[_PHONE],
            active="phone",
            confirmed=[_FROM_SHOP],
        )
    )
    assert result["fact_proposals"][0]["kind"] == "correction"


def test_a_second_item_gets_its_own_scope() -> None:
    question = "Muzlatkich ham sotib oldim, u ham ikki kundan keyin buzildi."
    result = analyze_turn(_turn(question, scopes=[_PHONE], active="phone"))
    assert result["proposed_scopes"] == [
        {"scope_id": "new:t:purchase_item:1", "kind": "purchase_item"}
    ]
    assert {fact["scope_id"] for fact in result["fact_proposals"]} == {"new:t:purchase_item:1"}


def test_exchange_for_another_model_stays_on_the_same_item() -> None:
    question = "Telefon nuqsonli chiqdi, boshqa modelga almashtirib berishsin."
    result = analyze_turn(_turn(question, scopes=[_PHONE], active="phone"))
    assert result["proposed_scopes"] == []
    assert [(fact["field"], fact["scope_id"]) for fact in result["fact_proposals"]] == [
        ("defect_reported", "phone")
    ]


def test_two_known_items_without_an_active_one_abstain() -> None:
    result = analyze_turn(_turn("Ikki kundan keyin buzildi.", scopes=[_PHONE, _FRIDGE]))
    assert result["journey"] == "purchase"
    assert result["fact_proposals"] == [] and result["proposed_scopes"] == []


def test_a_question_about_a_defect_states_no_fact() -> None:
    assert _facts("Ikki kundan keyin buzilsa, nima qilaman?") == []


def test_seller_mentions_that_conflict_propose_no_seller() -> None:
    facts = _facts("Do'kondan emas, tanishimdan oldim deb o'yladim, telefon buzildi.")
    assert all(field != "seller_type" for field, _, _ in facts)


def test_a_conditional_defect_in_a_statement_is_not_reported() -> None:
    assert all(
        field != "defect_reported" for field, _, _ in _facts("Telefon buzilsa, almashtiraman.")
    )
