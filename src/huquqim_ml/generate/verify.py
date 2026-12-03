"""Check model output against the passages it was given, before anyone sees it.

This mirrors the full-stack verifier so offline evaluation counts the same
outcomes. Model output is untrusted:

1. Each citation must name a passage sent in this request.
2. Each quote must be an exact substring of that passage's text after whitespace
   normalization only, and at least 10 characters long. A quote that would match
   only after unifying apostrophe variants (oʻ vs o') is still dropped, but counted
   as ``apostrophe_mismatch`` so evaluation can tell it apart from fabrication.
3. A claim with any failing citation is dropped whole. A claim is also dropped when its
   own wording adds what its quotes do not say: a number (digits) absent from every
   quote and cited locator (``unsupported_number``), or a certainty word such as
   "albatta" or "гарантированно" absent from its quotes (``unsupported_certainty``).
4. Any risk flag routes the answer to professional help; verified claims stay beside the referral.
5. If the model abstains, or no claim survives, the outcome is ``limited``.
6. Locators come from the request's passages, never from model text.

Output that is not JSON, breaks the ``GenerateResponse`` schema, or answers a
different request counts as an abstention.

In interview mode the follow-up must quote the condition in the law it checks:

7. The condition quote passes the same checks as a claim quote (rules 1–2).
8. A question whose condition overlaps one already in ``interview`` (same passage,
   one quote contains the other), or whose text equals an earlier question after
   case, apostrophe, whitespace and end-punctuation folding, is dropped as
   ``already_asked``; an "unknown" answer counts as asked.
9. With ``questions_left`` at 0 the follow-up is dropped as ``budget_spent``.
10. A dropped follow-up never drops claims. Repeated options are merged.

In plan mode every step of the action plan must be supported:

11. Each step citation names a passage or a procedure card from this request, and its
    quote passes rules 1–2 against that text. Claims may still cite passages only.
12. Every number in a step's text (days, amounts, percentages) must appear in one of
    its quotes or cited locators (so "13-modda" may be named), else the step is
    dropped as ``unsupported_number``.
13. A step with any failing citation is dropped; an option left without steps is
    dropped; a plan left without options is null. Only an ``answer`` or
    ``professional_help`` outcome keeps a plan.

A kept claim's quotes exist in the official text. That does not make the claim's
interpretation correct; that needs legal review.
"""

import json
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache
from typing import Any, Literal

from jsonschema import Draft7Validator

from huquqim_ml.common.text import APOSTROPHES, search_copy
from huquqim_ml.contracts import definition
from huquqim_ml.generate.request import GenerateRequest, is_interview, is_plan

MIN_QUOTE_CHARACTERS = 10
# The rule set's version. Go reproduces it via contracts/verifier_cases.json; bump it and
# regenerate the cases whenever a rule changes (v2: claim wording, repeated question text).
VERIFIER_VERSION = "verifier-v2"

Outcome = Literal["answer", "limited", "professional_help"]
QuoteDropReason = Literal[
    "unknown_passage", "short_quote", "quote_not_found", "apostrophe_mismatch"
]
DropReason = Literal[
    "unknown_passage",
    "short_quote",
    "quote_not_found",
    "apostrophe_mismatch",
    "unsupported_number",
    "unsupported_certainty",
]
FollowUpDropReason = Literal[
    "unknown_passage",
    "short_quote",
    "quote_not_found",
    "apostrophe_mismatch",
    "already_asked",
    "budget_spent",
]
PlanDropReason = Literal[
    "unknown_passage",
    "short_quote",
    "quote_not_found",
    "apostrophe_mismatch",
    "unsupported_number",
    "empty_option",
    "no_answer",
]
InvalidReason = Literal["invalid_json", "schema", "request_id_mismatch"]
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


@dataclass(frozen=True)
class VerifiedCitation:
    provision_version_id: str  # a card_id when ``source`` is "card"
    locator: str
    quote: str
    source: Literal["passage", "card"] = "passage"


@dataclass(frozen=True)
class VerifiedClaim:
    text: str
    citations: tuple[VerifiedCitation, ...]


@dataclass(frozen=True)
class VerifiedFollowUp:
    text: str
    condition: VerifiedCitation
    options: tuple[str, ...]


@dataclass(frozen=True)
class VerifiedStep:
    kind: str
    text: str
    citations: tuple[VerifiedCitation, ...]


@dataclass(frozen=True)
class VerifiedOption:
    title: str
    fits_goal: bool
    steps: tuple[VerifiedStep, ...]


@dataclass(frozen=True)
class Verification:
    outcome: Outcome
    claims: tuple[VerifiedClaim, ...] = ()
    dropped: Counter[DropReason] = field(default_factory=Counter)
    risk_flags: tuple[str, ...] = ()
    abstained: bool = False
    invalid: InvalidReason | None = None
    follow_up_question: str | None = None
    follow_up: VerifiedFollowUp | None = None
    follow_up_dropped: FollowUpDropReason | None = None
    plan: tuple[VerifiedOption, ...] | None = None
    plan_dropped: Counter[PlanDropReason] = field(default_factory=Counter)
    claim_indices: tuple[int, ...] = ()
    plan_indices: tuple[tuple[int, tuple[int, ...]], ...] = ()


def verify_response(request: GenerateRequest, response: str | Mapping[str, Any]) -> Verification:
    """Verify a raw model reply (JSON text) or a parsed response against ``request``."""
    if isinstance(response, str):
        try:
            response = json.loads(response)
        except (ValueError, RecursionError):
            return Verification("limited", abstained=True, invalid="invalid_json")
    if not isinstance(response, Mapping) or not _response_validator().is_valid(response):
        return Verification("limited", abstained=True, invalid="schema")
    if response["request_id"] != request["request_id"]:
        return Verification("limited", abstained=True, invalid="request_id_mismatch")

    quotes = _Quotes(request)
    kept: list[VerifiedClaim] = []
    claim_indices: list[int] = []
    dropped: Counter[DropReason] = Counter()
    for index, claim in enumerate(response["claims"]):
        citations: list[VerifiedCitation] = []
        failure: DropReason | None = None
        for citation in claim["citations"]:
            checked = quotes.check(citation["provision_version_id"], citation["quote"])
            if isinstance(checked, str):
                failure = checked
                break
            citations.append(checked)
        if failure is None and not _numbers_supported(claim["text"], citations):
            failure = "unsupported_number"
        if failure is None and _added_certainty(claim["text"], citations):
            failure = "unsupported_certainty"
        if failure:
            dropped[failure] += 1
        else:
            kept.append(VerifiedClaim(claim["text"], tuple(citations)))
            claim_indices.append(index)

    follow_up: VerifiedFollowUp | None = None
    follow_up_dropped: FollowUpDropReason | None = None
    follow_up_question = response["follow_up_question"]
    if is_interview(request):
        follow_up, follow_up_dropped = _verify_follow_up(request, response.get("follow_up"), quotes)
        follow_up_question = follow_up.text if follow_up else None

    risk_flags = tuple(sorted(response["risk_flags"]))
    abstained = bool(response["abstain"])
    outcome: Outcome
    if risk_flags:
        outcome = "professional_help"
    elif abstained or not kept:
        outcome = "limited"
    else:
        outcome = "answer"
    plan: tuple[VerifiedOption, ...] | None = None
    plan_indices: tuple[tuple[int, tuple[int, ...]], ...] = ()
    plan_dropped: Counter[PlanDropReason] = Counter()
    if is_plan(request) and response.get("plan") is not None:
        if outcome == "limited":
            plan_dropped["no_answer"] += 1
        else:
            plan, plan_indices = _verify_plan(
                response["plan"], _Quotes(request, cards=True), plan_dropped
            )
    return Verification(
        outcome,
        # A risk refers the person to a professional but keeps the claims that passed, so they
        # can see which articles apply; only a limited reply drops them.
        claims=() if outcome == "limited" else tuple(kept),
        dropped=dropped,
        risk_flags=risk_flags,
        abstained=abstained,
        follow_up_question=follow_up_question,
        follow_up=follow_up,
        follow_up_dropped=follow_up_dropped,
        plan=plan,
        plan_dropped=plan_dropped,
        claim_indices=tuple(claim_indices) if outcome != "limited" else (),
        plan_indices=plan_indices,
    )


class _Quotes:
    """Checks quotes against the passages, and in plan checks also the cards, of one request."""

    def __init__(self, request: GenerateRequest, *, cards: bool = False) -> None:
        # source ID -> (locator, kind, squashed text); a passage wins an ID clash with a card.
        self.sources: dict[str, tuple[str, Literal["passage", "card"], str]] = {}
        if cards:
            for card in request.get("procedure_cards", []):
                locator = f"Procedure card: {card['title']}"
                self.sources[card["card_id"]] = (locator, "card", _squash(card["text"]))
        for p in request["passages"]:
            self.sources[p["provision_version_id"]] = (p["locator"], "passage", _squash(p["text"]))
        self.unified = {
            sid: text.translate(APOSTROPHES) for sid, (_, _, text) in self.sources.items()
        }

    def check(self, pid: str, raw_quote: str) -> VerifiedCitation | QuoteDropReason:
        quote = _squash(raw_quote)
        if pid not in self.sources:
            return "unknown_passage"
        if len(quote) < MIN_QUOTE_CHARACTERS:
            return "short_quote"
        locator, source, text = self.sources[pid]
        if quote not in text:
            apostrophes_only = quote.translate(APOSTROPHES) in self.unified[pid]
            return "apostrophe_mismatch" if apostrophes_only else "quote_not_found"
        return VerifiedCitation(pid, locator, quote, source)


def _verify_plan(
    plan: Mapping[str, Any], quotes: _Quotes, dropped: Counter[PlanDropReason]
) -> tuple[tuple[VerifiedOption, ...] | None, tuple[tuple[int, tuple[int, ...]], ...]]:
    options: list[VerifiedOption] = []
    plan_indices: list[tuple[int, tuple[int, ...]]] = []
    for option_index, option in enumerate(plan["options"]):
        steps: list[VerifiedStep] = []
        step_indices: list[int] = []
        for step_index, step in enumerate(option["steps"]):
            citations: list[VerifiedCitation] = []
            failure: PlanDropReason | None = None
            for citation in step["citations"]:
                checked = quotes.check(citation["source_id"], citation["quote"])
                if isinstance(checked, str):
                    failure = checked
                    break
                citations.append(checked)
            if failure is None and not _numbers_supported(step["text"], citations):
                failure = "unsupported_number"
            if failure is not None:
                dropped[failure] += 1
                continue
            steps.append(VerifiedStep(step["kind"], step["text"], tuple(citations)))
            step_indices.append(step_index)
        if steps:
            options.append(VerifiedOption(option["title"], option["fits_goal"], tuple(steps)))
            plan_indices.append((option_index, tuple(step_indices)))
        else:
            dropped["empty_option"] += 1
    return tuple(options) or None, tuple(plan_indices)


# Words that promise an outcome. Folded like search text; a claim may use one only when
# its own quotes do (the law itself may say "kafolatlanadi": rights are guaranteed).
CERTAINTY_WORDS = (
    "albatta",
    "shubhasiz",
    "kafolatlanadi",
    "kafolat beramiz",
    "aniq yutasiz",
    "yutib chiqasiz",
    "албатта",
    "шубҳасиз",
    "кафолатланади",
    "гарантир",
    "несомненно",
    "обязательно выиграете",
    "вы выиграете",
)


def _added_certainty(text: str, citations: list[VerifiedCitation]) -> bool:
    """True when ``text`` uses a certainty word that none of its quotes contains."""
    claim = search_copy(text)
    quoted = search_copy(" ".join(c.quote for c in citations))
    return any(word in claim and word not in quoted for word in CERTAINTY_WORDS)


def _numbers_supported(text: str, citations: list[VerifiedCitation]) -> bool:
    """Every number in ``text`` appears in a quote or cited locator, as digits or as a
    number word ("uch kun" supports "3 kun"); 1,5 and 1.5 are equal."""
    quoted: set[str] = set()
    for citation in citations:
        source = f"{citation.quote} {citation.locator}"
        quoted |= {n.replace(",", ".") for n in _NUMBER.findall(source)}
        quoted |= {str(value) for value in _number_words(source)}
    return all(n.replace(",", ".") in quoted for n in _NUMBER.findall(text))


# Cardinal number words in Uzbek (Latin, Cyrillic) and Russian, with the endings laws use
# ("uchta", "uchinchi", "трёх"). Matched as whole words on search-folded text.
_UNITS = {
    1: ("bir", "бир", "один", "одна", "одно", "одного", "одной", "одному", "одним"),
    2: ("ikki", "икки", "два", "две", "двух", "двум"),
    3: ("uch", "уч", "три", "трех", "трёх", "трем"),
    4: ("to'rt", "тўрт", "четыре", "четырех", "четырёх"),
    5: ("besh", "беш", "пять", "пяти"),
    6: ("olti", "олти", "шесть", "шести"),
    7: ("yetti", "етти", "семь", "семи"),
    8: ("sakkiz", "саккиз", "восемь", "восьми"),
    9: ("to'qqiz", "тўққиз", "девять", "девяти"),
}
_TENS = {
    10: ("o'n", "ўн", "десять", "десяти"),
    20: ("yigirma", "йигирма", "двадцать", "двадцати"),
    30: ("o'ttiz", "ўттиз", "тридцать", "тридцати"),
    40: ("qirq", "қирқ", "сорок", "сорока"),
    50: ("ellik", "эллик", "пятьдесят", "пятидесяти"),
    60: ("oltmish", "олтмиш", "шестьдесят", "шестидесяти"),
    90: ("to'qson", "тўқсон", "девяносто"),
    100: ("yuz", "юз", "сто", "ста"),
}
_TEENS = {
    11: ("одиннадцать", "одиннадцати"),
    12: ("двенадцать", "двенадцати"),
    14: ("четырнадцать", "четырнадцати"),
    15: ("пятнадцать", "пятнадцати"),
}
_WORD_VALUES = {
    search_copy(word): value
    for table in (_UNITS, _TENS, _TEENS)
    for value, words in table.items()
    for word in words
}
_SUFFIX = r"(?:ta|tasi|inchi|nchi|ncha)?"
_NUMBER_WORD = re.compile(
    r"(?<!\w)("
    + "|".join(sorted(map(re.escape, _WORD_VALUES), key=len, reverse=True))
    + r")"
    + _SUFFIX
    + r"(?!\w)"
)


def _number_words(text: str) -> set[int]:
    """Values of number words in ``text``, plus tens followed by a unit ("o'n besh" = 15)."""
    values = [_WORD_VALUES[m.group(1)] for m in _NUMBER_WORD.finditer(search_copy(text))]
    found = set(values)
    found |= {a + b for a, b in zip(values, values[1:], strict=False) if a % 10 == 0 and 0 < b < 10}
    return found


def _verify_follow_up(
    request: GenerateRequest, follow_up: Mapping[str, Any] | None, quotes: _Quotes
) -> tuple[VerifiedFollowUp | None, FollowUpDropReason | None]:
    if follow_up is None:
        return None, None
    if request.get("questions_left", 0) <= 0:
        return None, "budget_spent"
    condition = follow_up["condition"]
    checked = quotes.check(condition["provision_version_id"], condition["quote"])
    if isinstance(checked, str):
        return None, checked
    text = _question_key(follow_up["text"])
    for step in request.get("interview", []):
        if _question_key(step["question"]) == text:
            return None, "already_asked"
        asked = step["condition"]
        before = _squash(asked["quote"])
        if asked["provision_version_id"] == checked.provision_version_id and (
            before in checked.quote or checked.quote in before
        ):
            return None, "already_asked"
    options = tuple(dict.fromkeys(option.strip() for option in follow_up["options"]))
    return VerifiedFollowUp(follow_up["text"], checked, tuple(o for o in options if o)), None


def _question_key(text: str) -> str:
    """A question folded for repeat detection: case, apostrophes, spaces, end punctuation."""
    return " ".join(text.translate(APOSTROPHES).casefold().split()).rstrip(" ?.!؟")


def _squash(text: str) -> str:
    """Collapse runs of whitespace; nothing else is normalized."""
    return " ".join(text.split())


@cache
def _response_validator() -> Draft7Validator:
    return Draft7Validator(definition("generate", "GenerateResponse"))
