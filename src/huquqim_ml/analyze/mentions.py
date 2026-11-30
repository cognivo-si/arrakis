"""Extract explicit pilot facts from short statements, retaining original code-point offsets."""

import re
import unicodedata
from collections import defaultdict
from datetime import date
from typing import TypedDict

from huquqim_ml.common.text import APOSTROPHES


class Mention(TypedDict):
    field: str
    value: str
    start: int
    end: int


# Each pattern matches a whole statement. A capture narrows the evidence span.
# For dates and periods the captured literal also supplies the normalized value.
_WAGE = r"(?:(?:ish haqim|oyligim|maoshim|иш ҳақим|ойлигим|маошим)\s+)?"
_RU_WAGE = r"(?:мне\s+)?(?:зарплату\s+)?"
_DATE = r"([0-9]{4}-[0-9]{2}-[0-9]{2})"
_PERIOD = r"([0-9]{4}-(?:0[1-9]|1[0-2]))"
_RULES = [
    ("payment_status", "partial", _WAGE + r"(qisman|қисман)\s+(?:to'landi|тўланди)"),
    ("payment_status", "partial", r"(?:oyligimning bir qismi tushdi|ойлигимнинг бир қисми тушди)"),
    ("payment_status", "partial", _RU_WAGE + r"(?:выплатили|заплатили)\s+(частично)"),
    ("payment_status", "full", _WAGE + r"(to'liq|тўлиқ)\s+(?:to'landi|тўланди)"),
    ("payment_status", "full", _RU_WAGE + r"(?:выплатили|заплатили)\s+(полностью)"),
    ("payment_status", "none", _WAGE + r"(?:(?:umuman )?to'lanmadi|(?:умуман )?тўланмади)"),
    ("payment_status", "none", _RU_WAGE + r"не выплатили (?:ничего|ни копейки)"),
    ("payment_status", "none", r"(?:мне )?не выплатили зарплату"),
    ("seller_type", "business", r"(do'kondan|дўкондан)\s+(?:sotib oldim|oldim|сотиб олдим|олдим)"),
    ("seller_type", "business", r"купил[аи]?\s+(в магазине)"),
    (
        "seller_type",
        "private",
        r"(jismoniy shaxsdan|жисмоний шахсдан)\s+(?:sotib oldim|сотиб олдим)",
    ),
    ("seller_type", "private", r"купил[аи]?\s+(у частного лица)"),
    (
        "defect_reported",
        "yes",
        r"nuqson haqida sotuvchiga xabar berdim|нуқсон ҳақида сотувчига хабар бердим",
    ),
    (
        "defect_reported",
        "no",
        r"nuqson haqida sotuvchiga xabar bermadim|нуқсон ҳақида сотувчига хабар бермадим",
    ),
    ("defect_reported", "yes", r"(?:я )?сообщил[аи]? продавцу о дефекте"),
    ("defect_reported", "no", r"(?:я )?не сообщил[аи]? продавцу о дефекте"),
    ("purchase_date", None, r"(?:xarid sanasi|харид санаси|дата покупки)\s*:\s*" + _DATE),
    ("purchase_date", None, r"(?:telefonni\s+)?" + _DATE + r" kuni sotib oldim"),
    ("purchase_date", None, r"(?:телефонни\s+)?" + _DATE + r" куни сотиб олдим"),
    ("payment_due_date", None, r"(?:to'lov muddati|тўлов муддати|срок выплаты)\s*:\s*" + _DATE),
    ("payment_period", None, r"(?:to'lov davri|тўлов даври|период выплаты)\s*:\s*" + _PERIOD),
]
_PATTERNS = [(field, value, re.compile(pattern, re.I)) for field, value, pattern in _RULES]
_STATEMENT = re.compile(r"([^.!?;\n…]+)([.!?;\n…]*)")


def extract_mentions(question: str, supplied_fields: set[str]) -> list[Mention]:
    """Suggest one unambiguous value per unanswered field, in original evidence order."""
    # Apostrophe aliases are one character each. Never collapse spaces or casefold this copy.
    text = question.translate(APOSTROPHES)
    evidence: dict[str, dict[str, Mention]] = defaultdict(dict)
    for statement in _STATEMENT.finditer(text):
        if "?" in statement[2]:
            continue
        start, end = statement.span(1)
        while start < end and (text[start].isspace() or unicodedata.category(text[start]) == "So"):
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        for field, fixed_value, pattern in _PATTERNS:
            match = pattern.fullmatch(text, start, end)
            if not match:
                continue
            left, right = match.span(1 if match.lastindex else 0)
            value = fixed_value or text[left:right]
            if field in {"purchase_date", "payment_due_date"}:
                try:
                    date.fromisoformat(value)
                except ValueError:
                    continue
            evidence[field].setdefault(
                value, Mention(field=field, value=value, start=left, end=right)
            )
            break

    # A single status cannot be assigned to a particular month in a multi-period statement.
    omitted = supplied_fields
    if len(evidence.get("payment_period", {})) > 1:
        omitted = omitted | {"payment_status"}
    mentions = [
        next(iter(values.values()))
        for field, values in evidence.items()
        if field not in omitted and len(values) == 1
    ]
    return sorted(mentions, key=lambda mention: mention["start"])
