"""Check model output against the passages it was given, before anyone sees it.

This mirrors the full-stack verifier so offline evaluation counts the same
outcomes. Model output is untrusted:

1. Each citation must name a passage sent in this request.
2. Each quote must be an exact substring of that passage's text after whitespace
   normalization only, and at least 10 characters long. A quote that would match
   only after unifying apostrophe variants (oʻ vs o') is still dropped, but counted
   as ``apostrophe_mismatch`` so evaluation can tell it apart from fabrication.
3. A claim with any failing citation is dropped whole.
4. Any risk flag routes the answer to professional help.
5. If the model abstains, or no claim survives, the outcome is ``limited``.
6. Locators come from the request's passages, never from model text.

Output that is not JSON, breaks the ``GenerateResponse`` schema, or answers a
different request counts as an abstention.

In interview mode the follow-up must quote the condition in the law it checks:

7. The condition quote passes the same checks as a claim quote (rules 1–2).
8. A question whose condition overlaps one already in ``interview`` (same passage,
   one quote contains the other) is dropped as ``already_asked``; an "unknown"
   answer counts as asked.
9. With ``questions_left`` at 0 the follow-up is dropped as ``budget_spent``.
10. A dropped follow-up never drops claims. Repeated options are merged.

A kept claim's quotes exist in the official text. That does not make the claim's
interpretation correct; that needs legal review.
"""

import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache
from typing import Any, Literal

from jsonschema import Draft7Validator

from huquqim_ml.common.text import APOSTROPHES
from huquqim_ml.contracts import definition
from huquqim_ml.generate.request import GenerateRequest, is_interview

MIN_QUOTE_CHARACTERS = 10

Outcome = Literal["answer", "limited", "professional_help"]
DropReason = Literal["unknown_passage", "short_quote", "quote_not_found", "apostrophe_mismatch"]
FollowUpDropReason = Literal[
    "unknown_passage",
    "short_quote",
    "quote_not_found",
    "apostrophe_mismatch",
    "already_asked",
    "budget_spent",
]
InvalidReason = Literal["invalid_json", "schema", "request_id_mismatch"]


@dataclass(frozen=True)
class VerifiedCitation:
    provision_version_id: str
    locator: str
    quote: str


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
    dropped: Counter[DropReason] = Counter()
    for claim in response["claims"]:
        citations: list[VerifiedCitation] = []
        failure: DropReason | None = None
        for citation in claim["citations"]:
            checked = quotes.check(citation["provision_version_id"], citation["quote"])
            if isinstance(checked, str):
                failure = checked
                break
            citations.append(checked)
        if failure:
            dropped[failure] += 1
        else:
            kept.append(VerifiedClaim(claim["text"], tuple(citations)))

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
    return Verification(
        outcome,
        claims=() if outcome != "answer" else tuple(kept),
        dropped=dropped,
        risk_flags=risk_flags,
        abstained=abstained,
        follow_up_question=follow_up_question,
        follow_up=follow_up,
        follow_up_dropped=follow_up_dropped,
    )


class _Quotes:
    """Checks quotes against the passages of one request."""

    def __init__(self, request: GenerateRequest) -> None:
        self.passages = {p["provision_version_id"]: p for p in request["passages"]}
        self.texts = {pid: _squash(p["text"]) for pid, p in self.passages.items()}
        self.unified = {pid: text.translate(APOSTROPHES) for pid, text in self.texts.items()}

    def check(self, pid: str, raw_quote: str) -> VerifiedCitation | DropReason:
        quote = _squash(raw_quote)
        if pid not in self.passages:
            return "unknown_passage"
        if len(quote) < MIN_QUOTE_CHARACTERS:
            return "short_quote"
        if quote not in self.texts[pid]:
            apostrophes_only = quote.translate(APOSTROPHES) in self.unified[pid]
            return "apostrophe_mismatch" if apostrophes_only else "quote_not_found"
        return VerifiedCitation(pid, self.passages[pid]["locator"], quote)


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
    for step in request.get("interview", []):
        asked = step["condition"]
        before = _squash(asked["quote"])
        if asked["provision_version_id"] == checked.provision_version_id and (
            before in checked.quote or checked.quote in before
        ):
            return None, "already_asked"
    options = tuple(dict.fromkeys(option.strip() for option in follow_up["options"]))
    return VerifiedFollowUp(follow_up["text"], checked, tuple(o for o in options if o)), None


def _squash(text: str) -> str:
    """Collapse runs of whitespace; nothing else is normalized."""
    return " ".join(text.split())


@cache
def _response_validator() -> Draft7Validator:
    return Draft7Validator(definition("generate", "GenerateResponse"))
