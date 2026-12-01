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
from huquqim_ml.generate.request import GenerateRequest

MIN_QUOTE_CHARACTERS = 10

Outcome = Literal["answer", "limited", "professional_help"]
DropReason = Literal["unknown_passage", "short_quote", "quote_not_found", "apostrophe_mismatch"]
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
class Verification:
    outcome: Outcome
    claims: tuple[VerifiedClaim, ...] = ()
    dropped: Counter[DropReason] = field(default_factory=Counter)
    risk_flags: tuple[str, ...] = ()
    abstained: bool = False
    invalid: InvalidReason | None = None
    follow_up_question: str | None = None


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

    passages = {p["provision_version_id"]: p for p in request["passages"]}
    texts = {pid: _squash(p["text"]) for pid, p in passages.items()}
    unified = {pid: text.translate(APOSTROPHES) for pid, text in texts.items()}
    kept: list[VerifiedClaim] = []
    dropped: Counter[DropReason] = Counter()
    for claim in response["claims"]:
        citations: list[VerifiedCitation] = []
        failure: DropReason | None = None
        for citation in claim["citations"]:
            pid, quote = citation["provision_version_id"], _squash(citation["quote"])
            if pid not in passages:
                failure = "unknown_passage"
            elif len(quote) < MIN_QUOTE_CHARACTERS:
                failure = "short_quote"
            elif quote not in texts[pid]:
                apostrophes_only = quote.translate(APOSTROPHES) in unified[pid]
                failure = "apostrophe_mismatch" if apostrophes_only else "quote_not_found"
            else:
                citations.append(VerifiedCitation(pid, passages[pid]["locator"], quote))
                continue
            break
        if failure:
            dropped[failure] += 1
        else:
            kept.append(VerifiedClaim(claim["text"], tuple(citations)))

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
        follow_up_question=response["follow_up_question"],
    )


def _squash(text: str) -> str:
    """Collapse runs of whitespace; nothing else is normalized."""
    return " ".join(text.split())


@cache
def _response_validator() -> Draft7Validator:
    return Draft7Validator(definition("generate", "GenerateResponse"))
