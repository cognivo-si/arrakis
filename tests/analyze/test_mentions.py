import pytest

from huquqim_ml.analyze.mentions import extract_mentions


@pytest.mark.parametrize(
    ("question", "field", "value", "evidence"),
    [
        ("🙂  QISMAN   TOʻLANDI.", "payment_status", "partial", "QISMAN"),
        (
            "Ойлигимнинг бир қисми тушди.",
            "payment_status",
            "partial",
            "Ойлигимнинг бир қисми тушди",
        ),
        ("Зарплату выплатили полностью.", "payment_status", "full", "полностью"),
        ("Ish haqim umuman to’lanmadi.", "payment_status", "none", "Ish haqim umuman to’lanmadi"),
        ("Do‘kondan sotib oldim.", "seller_type", "business", "Do‘kondan"),
        ("Купила у частного лица.", "seller_type", "private", "у частного лица"),
        (
            "Я не сообщил продавцу о дефекте.",
            "defect_reported",
            "no",
            "Я не сообщил продавцу о дефекте",
        ),
        (
            "Nuqson haqida sotuvchiga xabar berdim.",
            "defect_reported",
            "yes",
            "Nuqson haqida sotuvchiga xabar berdim",
        ),
        ("Телефонни 2024-02-29 куни сотиб олдим.", "purchase_date", "2024-02-29", "2024-02-29"),
        ("To‘lov muddati: 2026-11-30.", "payment_due_date", "2026-11-30", "2026-11-30"),
        ("Период выплаты: 2026-11.", "payment_period", "2026-11", "2026-11"),
    ],
)
def test_mention_cites_original_text(question: str, field: str, value: str, evidence: str) -> None:
    (mention,) = extract_mentions(question, set())
    assert (mention["field"], mention["value"]) == (field, value)
    assert question[mention["start"] : mention["end"]] == evidence


@pytest.mark.parametrize(
    "question",
    [
        "Qisman to‘landimi?",
        "Qisman to‘landi?!",
        "Agar qisman to‘landi desam nima bo‘ladi?",
        "Qisman to‘landi deb ayta olmayman.",
        "Мне зарплату выплатили не полностью.",
        "Xarid sanasi: 2025-02-29.",
        "To‘lov davri: 2025-13.",
        "To‘lov davri: 2025-03-10.",
        "Kecha 2026-11-30 haqida gaplashdik.",
        "2026-11-30.",
        "Qisman to‘landi. To‘liq to‘landi.",
        "To‘lov davri: 2026-09. To‘lov davri: 2026-10. Qisman to‘landi.",
    ],
)
def test_abstains_on_unsupported_or_conflicting_statements(question: str) -> None:
    assert extract_mentions(question, set()) == []


def test_distinct_fields_keep_original_order_and_duplicate_values_use_first_span() -> None:
    question = "Xarid sanasi: 2024-02-29. Do‘kondan oldim. Do‘kondan oldim."
    mentions = extract_mentions(question, set())
    assert [(m["field"], m["value"]) for m in mentions] == [
        ("purchase_date", "2024-02-29"),
        ("seller_type", "business"),
    ]
    assert mentions[1]["start"] == question.index("Do‘kondan")
