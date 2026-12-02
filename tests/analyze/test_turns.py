import json
from pathlib import Path
from typing import Literal

import pytest

from huquqim_ml.analyze.turns import (
    ConfirmedFact,
    FactProposal,
    PendingQuestion,
    RiskCue,
    Scope,
    TurnAnalysis,
    TurnInput,
    analyze_turn,
)

_DEMO = json.loads((Path(__file__).parents[1] / "fixtures/turn_analysis_demo.json").read_bytes())
_OCTOBER: Scope = {"scope_id": "october", "kind": "pay_period"}
_OCTOBER_MONTH: ConfirmedFact = {"scope_id": "october", "field": "payment_month", "value": 10}
_OCTOBER_PARTIAL: ConfirmedFact = {
    "scope_id": "october",
    "field": "payment_status",
    "value": "partial",
}
_PENDING_YEAR: PendingQuestion = {
    "question_id": "ask-year",
    "field": "payment_year",
    "scope_id": "october",
}


def _turn(
    question: str,
    *,
    scopes: list[Scope] | None = None,
    active: str | None = None,
    pending: PendingQuestion | None = None,
    confirmed: list[ConfirmedFact] | None = None,
) -> TurnInput:
    return {
        "turn_id": "test-turn",
        "question": question,
        "answer_locale": "uz_latn",
        "scopes": [] if scopes is None else scopes,
        "active_scope_id": active,
        "pending_question": pending,
        "confirmed_facts": [] if confirmed is None else confirmed,
    }


def _assert_spans(
    question: str, facts: list[FactProposal] | list[RiskCue], expected: list[str]
) -> None:
    for fact, evidence in zip(facts, expected, strict=True):
        start, end = fact["start"], fact["end"]
        assert 0 <= start < end <= len(question)
        assert (start, end) == (question.index(evidence), question.index(evidence) + len(evidence))
        assert question[start:end] == evidence


@pytest.mark.parametrize(
    ("turn", "expected", "evidence"),
    [
        pytest.param(row["turn"], row["expected"], row["fact_evidence"], id=row["turn"]["turn_id"])
        for row in _DEMO["examples"]
    ],
)
def test_wages_demo_matches_proposal(
    turn: TurnInput, expected: TurnAnalysis, evidence: list[str]
) -> None:
    actual = analyze_turn(turn)
    assert actual == expected
    _assert_spans(turn["question"], actual["fact_proposals"], evidence)


@pytest.mark.parametrize(
    ("month", "latin", "cyrillic", "russian"),
    [
        (1, "yanvar", "январ", "январе"),
        (2, "fevral", "феврал", "февраля"),
        (3, "mart", "март", "марте"),
        (4, "aprel", "апрел", "апреля"),
        (5, "may", "май", "мае"),
        (6, "iyun", "июн", "июня"),
        (7, "iyul", "июл", "июле"),
        (8, "avgust", "август", "августа"),
        (9, "sentabr", "сентябр", "сентябре"),
        (10, "oktyabr", "октябрда", "октябре"),
        (11, "noyabr", "ноябр", "ноября"),
        (12, "dekabr", "декабр", "декабре"),
    ],
)
def test_all_months_across_supported_scripts(
    month: int, latin: str, cyrillic: str, russian: str
) -> None:
    for word, question in [
        (latin, f"{latin} maoshim"),
        (cyrillic, f"{cyrillic} ойлик"),
        (russian, f"Зарплата в {russian}"),
    ]:
        result = analyze_turn(_turn(question))
        assert result["journey"] == "wages"
        (fact,) = result["fact_proposals"]
        assert fact["field"] == "payment_month" and fact["value"] == month
        assert fact["kind"] == "new" and fact["scope_id"] == "new:test-turn:pay_period:1"
        _assert_spans(question, result["fact_proposals"], [word])


@pytest.mark.parametrize(
    ("month_form", "wage_term"),
    [
        ("Oktabr", "oylik"),
        ("oktabrda", "ish haqi"),
        ("oktabrning", "oyligi"),
        ("Октябр", "маош"),
        ("октябрда", "иш ҳақи"),
        ("октябрь", "зарплата"),
        ("октября", "зарплата"),
    ],
)
def test_october_inflections_preserve_full_evidence(month_form: str, wage_term: str) -> None:
    question = f"{month_form} {wage_term}"
    result = analyze_turn(_turn(question))
    assert result["journey"] == "wages"
    (fact,) = result["fact_proposals"]
    assert (fact["field"], fact["value"]) == ("payment_month", 10)
    _assert_spans(question, result["fact_proposals"], [month_form])


@pytest.mark.parametrize(
    ("question", "evidence"),
    [
        ("Oktabr oyligini to'lashmadi", ["Oktabr", "to'lashmadi"]),
        ("Мне не выплатили.", ["не выплатили"]),
        ("Октябр маошини беришмади.", ["Октябр", "беришмади"]),
    ],
)
def test_negated_wage_payments_are_never_full(question: str, evidence: list[str]) -> None:
    result = analyze_turn(_turn(question))
    assert result["journey"] == "wages"
    assert [
        fact["value"] for fact in result["fact_proposals"] if fact["field"] == "payment_status"
    ] == ["none"]
    _assert_spans(question, result["fact_proposals"], evidence)


def test_single_status_is_ambiguous_across_two_months() -> None:
    question = "Sentabr va oktabr oyligimni olmadim"
    result = analyze_turn(_turn(question))
    ids = ["new:test-turn:pay_period:1", "new:test-turn:pay_period:2"]
    assert result["proposed_scopes"] == [{"scope_id": scope, "kind": "pay_period"} for scope in ids]
    assert [
        (fact["field"], fact["value"], fact["scope_id"]) for fact in result["fact_proposals"]
    ] == [
        ("payment_month", 9, ids[0]),
        ("payment_month", 10, ids[1]),
    ]
    _assert_spans(question, result["fact_proposals"], ["Sentabr", "oktabr"])


def test_separate_month_clauses_keep_their_own_status() -> None:
    question = "Sentabr maoshini qisman to‘lashdi, oktabr oyligini bermadi."
    result = analyze_turn(_turn(question))
    ids = ["new:test-turn:pay_period:1", "new:test-turn:pay_period:2"]
    assert [(fact["value"], fact["scope_id"]) for fact in result["fact_proposals"]] == [
        (9, ids[0]),
        ("partial", ids[0]),
        (10, ids[1]),
        ("none", ids[1]),
    ]
    _assert_spans(
        question, result["fact_proposals"], ["Sentabr", "qisman to‘lashdi", "oktabr", "bermadi"]
    )


@pytest.mark.parametrize("evidence", ["bilmayman", "билмайман", "не знаю"])
@pytest.mark.parametrize("field", ["payment_month", "payment_year", "payment_status"])
def test_explicit_unknown_answers_bind_only_to_the_pending_field(
    evidence: str, field: Literal["payment_month", "payment_year", "payment_status"]
) -> None:
    question = f"  {evidence}."
    pending: PendingQuestion = {"question_id": "ask", "field": field, "scope_id": "october"}
    result = analyze_turn(_turn(question, scopes=[_OCTOBER], pending=pending))
    assert result["journey"] == "wages" and result["proposed_scopes"] == []
    (fact,) = result["fact_proposals"]
    assert (fact["field"], fact["value"], fact["kind"], fact["scope_id"]) == (
        field,
        "unknown",
        "answer_to_pending",
        "october",
    )
    _assert_spans(question, result["fact_proposals"], [evidence])


@pytest.mark.parametrize(
    ("question", "evidence"),
    [
        ("2025 yil oktabr oyligi berilmadi", ["2025", "oktabr", "berilmadi"]),
        ("2025 йил октябр маоши берилмади", ["2025", "октябр", "берилмади"]),
        ("В 2025 году за октябрь зарплату не выплатили", ["2025", "октябрь", "не выплатили"]),
    ],
)
def test_explicit_year_cue_in_an_open_turn(question: str, evidence: list[str]) -> None:
    result = analyze_turn(_turn(question))
    assert [(fact["field"], fact["value"]) for fact in result["fact_proposals"]] == [
        ("payment_year", 2025),
        ("payment_month", 10),
        ("payment_status", "none"),
    ]
    _assert_spans(question, result["fact_proposals"], evidence)


@pytest.mark.parametrize(
    "evidence",
    ["ishdan bo'shatishdi", "ishdan haydashdi", "ишдан бўшатишди", "уволили"],
)
def test_dismissal_cue_has_a_scope_only_when_one_is_resolved(evidence: str) -> None:
    alone = f"🙂 {evidence}."
    result = analyze_turn(_turn(alone))
    assert result["fact_proposals"] == [] and result["proposed_scopes"] == []
    (cue,) = result["risk_cues"]
    assert cue["code"] == "dismissal" and cue["scope_id"] is None
    _assert_spans(alone, result["risk_cues"], [evidence])

    together = f"Oktabr maoshimni bermadi. {evidence}."
    result = analyze_turn(_turn(together))
    (cue,) = result["risk_cues"]
    assert cue["code"] == "dismissal" and cue["scope_id"] == "new:test-turn:pay_period:1"
    _assert_spans(together, result["risk_cues"], [evidence])
    _assert_spans(together, result["fact_proposals"], ["Oktabr", "bermadi"])


def test_topic_switch_does_not_populate_a_pending_wage_field() -> None:
    turn = _turn(
        "Telefon oldim. Ikki kundan keyin ishlamay qoldi.",
        scopes=[_OCTOBER],
        active="october",
        pending=_PENDING_YEAR,
        confirmed=[_OCTOBER_MONTH],
    )
    result = analyze_turn(turn)
    assert result["journey"] == "purchase"
    assert result["proposed_scopes"] == [
        {"scope_id": "new:test-turn:purchase_item:1", "kind": "purchase_item"}
    ]
    assert [fact["field"] for fact in result["fact_proposals"]] == [
        "days_after_purchase",
        "defect_reported",
    ]
    assert all(fact["scope_id"] != "october" for fact in result["fact_proposals"])


@pytest.mark.parametrize("apostrophe", ["'", "‘", "’", "ʻ"])
def test_raw_offsets_survive_apostrophes_emoji_and_unicode_case_expansion(apostrophe: str) -> None:
    evidence = f"to{apostrophe}lashmadi"
    question = f"  🙂 İ: Oktabr ish haqini {evidence}."
    result = analyze_turn(_turn(question))
    _assert_spans(question, result["fact_proposals"], ["Oktabr", evidence])


@pytest.mark.parametrize(
    "marker", ["Aslida", "Adashdim", "xato", "Адашдим", "Ошибся", "На самом деле"]
)
def test_explicit_correction_wins_over_pending_reply(marker: str) -> None:
    question = f"{marker}, 2026."
    year: ConfirmedFact = {"field": "payment_year", "scope_id": "october", "value": 2025}
    result = analyze_turn(
        _turn(question, scopes=[_OCTOBER], pending=_PENDING_YEAR, confirmed=[year])
    )
    (fact,) = result["fact_proposals"]
    assert (fact["value"], fact["kind"], fact["scope_id"]) == (2026, "correction", "october")
    _assert_spans(question, result["fact_proposals"], ["2026"])


def test_different_month_creates_new_scope_and_same_month_resolves_to_known_scope() -> None:
    question = "Noyabr maoshimni to‘lashmadi."
    result = analyze_turn(
        _turn(question, scopes=[_OCTOBER], active="october", confirmed=[_OCTOBER_MONTH])
    )
    assert result["proposed_scopes"] == [
        {"scope_id": "new:test-turn:pay_period:1", "kind": "pay_period"}
    ]
    assert all(
        fact["scope_id"] == "new:test-turn:pay_period:1" for fact in result["fact_proposals"]
    )
    _assert_spans(question, result["fact_proposals"], ["Noyabr", "to‘lashmadi"])

    question = "Oktabr maoshimni to‘liq to‘lashdi."
    result = analyze_turn(
        _turn(question, scopes=[_OCTOBER], confirmed=[_OCTOBER_MONTH, _OCTOBER_PARTIAL])
    )
    (fact,) = result["fact_proposals"]
    assert (fact["value"], fact["kind"], fact["scope_id"]) == ("full", "correction", "october")
    _assert_spans(question, result["fact_proposals"], ["to‘liq to‘lashdi"])


def test_ambiguous_existing_periods_abstain_without_active_scope() -> None:
    scopes: list[Scope] = [_OCTOBER, {"scope_id": "november", "kind": "pay_period"}]
    result = analyze_turn(_turn("Maoshimni berishmadi.", scopes=scopes))
    assert result["journey"] == "wages"
    assert result["proposed_scopes"] == [] and result["fact_proposals"] == []


@pytest.mark.parametrize(
    ("question", "month", "status", "evidence"),
    [
        ("Yanvarda maoshning yarmi tushdi.", 1, "partial", ["Yanvarda", "yarmi tushdi"]),
        ("Феврал маошини беришмаяпти.", 2, "none", ["Феврал", "беришмаяпти"]),
        ("Зарплату за март так и не перечислили.", 3, "none", ["март", "не перечислили"]),
        (
            "В апреле зарплату перечислили полностью.",
            4,
            "full",
            ["апреле", "перечислили полностью"],
        ),
        (
            "Noyabr oyligimning qolgan qismini bugun berishdi.",
            11,
            "full",
            ["Noyabr", "qolgan qismini bugun berishdi"],
        ),
    ],
)
def test_wage_status_variants_keep_the_literal_evidence(
    question: str, month: int, status: str, evidence: list[str]
) -> None:
    result = analyze_turn(_turn(question))
    assert [(fact["field"], fact["value"]) for fact in result["fact_proposals"]] == [
        ("payment_month", month),
        ("payment_status", status),
    ]
    _assert_spans(question, result["fact_proposals"], evidence)


@pytest.mark.parametrize(
    "question", ["Маошнинг қолганини тўлашмади.", "Зарплату не выплатили полностью."]
)
def test_negated_remainder_or_fullness_does_not_propose_no_pay(question: str) -> None:
    result = analyze_turn(_turn(question))
    assert result["journey"] == "wages" and result["fact_proposals"] == []


def test_two_explicit_months_do_not_both_reuse_an_unidentified_active_period() -> None:
    question = "Sentabr va oktabr oyligimni olmadim"
    result = analyze_turn(_turn(question, scopes=[_OCTOBER], active="october"))
    assert [fact["scope_id"] for fact in result["fact_proposals"]] == [
        "new:test-turn:pay_period:1",
        "new:test-turn:pay_period:2",
    ]
    _assert_spans(question, result["fact_proposals"], ["Sentabr", "oktabr"])


def test_conflicting_years_do_not_guess_one_period_for_the_same_month() -> None:
    result = analyze_turn(_turn("2025 yil oktabr va 2026 yil oktabr maoshini bermadi."))
    assert result["journey"] == "wages"
    assert result["proposed_scopes"] == [] and result["fact_proposals"] == []


def test_numeric_amount_without_year_cue_is_not_a_year() -> None:
    question = "Oktabr maoshimdan 2026 so‘m oldim."
    result = analyze_turn(_turn(question))
    assert [fact["field"] for fact in result["fact_proposals"]] == ["payment_month"]
    _assert_spans(question, result["fact_proposals"], ["Oktabr"])


@pytest.mark.parametrize(
    "evidence",
    [
        "ishdan chiqarishdi",
        "Ishdan haydaldim",
        "ишдан чиқаришди",
        "сократили",
        "уволен",
        "qisqartirishga tushdim",
    ],
)
def test_common_dismissal_wordings_raise_a_cue(evidence: str) -> None:
    question = f"Meni {evidence}."
    result = analyze_turn(_turn(question))
    (cue,) = result["risk_cues"]
    assert cue["code"] == "dismissal"
    _assert_spans(question, result["risk_cues"], [evidence])


@pytest.mark.parametrize(
    "question",
    [
        "Meni ishdan bo'shatishmadi, lekin oyligimni bermadi.",
        "Ишдан ҳайдашмади.",
        "Меня не уволили, но зарплату не выплатили.",
        "Ishdan chiqdim, oxirgi oyligimni berishmadi.",
    ],
)
def test_negated_dismissal_or_resignation_raises_no_cue(question: str) -> None:
    assert analyze_turn(_turn(question))["risk_cues"] == []


def test_explicit_month_correction_revises_the_active_period() -> None:
    question = "Adashdim, sentabr oyligi edi."
    result = analyze_turn(
        _turn(question, scopes=[_OCTOBER], active="october", confirmed=[_OCTOBER_MONTH])
    )
    assert result["proposed_scopes"] == []
    (fact,) = result["fact_proposals"]
    assert (fact["field"], fact["value"], fact["scope_id"], fact["kind"]) == (
        "payment_month",
        9,
        "october",
        "correction",
    )
    _assert_spans(question, result["fact_proposals"], ["sentabr"])


@pytest.mark.parametrize(
    ("question", "field", "value", "evidence"),
    [
        ("Oktabr oyi.", "payment_month", 10, "Oktabr"),
        ("Yo'q, bermadi.", "payment_status", "none", "bermadi"),
    ],
)
def test_longer_reply_to_the_pending_field_is_an_answer(
    question: str,
    field: Literal["payment_month", "payment_status"],
    value: int | str,
    evidence: str,
) -> None:
    pending: PendingQuestion = {"question_id": "ask", "field": field, "scope_id": "october"}
    result = analyze_turn(_turn(question, scopes=[_OCTOBER], active="october", pending=pending))
    (fact,) = result["fact_proposals"]
    assert (fact["field"], fact["value"], fact["kind"]) == (field, value, "answer_to_pending")
    _assert_spans(question, result["fact_proposals"], [evidence])


def test_wage_and_purchase_cues_together_are_mixed() -> None:
    result = analyze_turn(_turn("Oyligimga telefon sotib oldim, ishlamay qoldi."))
    assert result["journey"] == "mixed" and result["fact_proposals"] == []


@pytest.mark.parametrize(
    ("question", "evidence"),
    [
        ("Oktabr oyligim hali tushmadi.", ["Oktabr", "tushmadi"]),
        ("Oktabr oyligimni ololmadim.", ["Oktabr", "ololmadim"]),
        ("Октябр ойлигим тушмади.", ["Октябр", "тушмади"]),
    ],
)
def test_everyday_unpaid_wordings_mean_none(question: str, evidence: list[str]) -> None:
    result = analyze_turn(_turn(question))
    assert [fact["value"] for fact in result["fact_proposals"]] == [10, "none"]
    _assert_spans(question, result["fact_proposals"], evidence)


def test_not_paid_in_full_is_not_unpaid() -> None:
    result = analyze_turn(_turn("Oktabr oyligini to'liq bermadi."))
    assert [fact["field"] for fact in result["fact_proposals"]] == ["payment_month"]


@pytest.mark.parametrize("year_form", ["2025-yilgi", "2025-yilning", "2025 йилги"])
def test_inflected_year_markers(year_form: str) -> None:
    question = f"{year_form} oktabr oyligini bermadi."
    result = analyze_turn(_turn(question))
    assert result["fact_proposals"][0]["field"] == "payment_year"
    assert result["fact_proposals"][0]["value"] == 2025
    _assert_spans(question, result["fact_proposals"][:1], ["2025"])


def test_short_reply_ignores_a_trailing_emoji() -> None:
    result = analyze_turn(_turn("2026 🙂", scopes=[_OCTOBER], pending=_PENDING_YEAR))
    (fact,) = result["fact_proposals"]
    assert (fact["value"], fact["kind"]) == (2026, "answer_to_pending")
