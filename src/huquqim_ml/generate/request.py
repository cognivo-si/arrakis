"""Build ``GenerateRequest`` payloads (``contracts/generate.schema.json``) from a corpus.

In production the full-stack service loads passages from canonical storage and
sends the request. This builder produces the same shape from a local corpus and
BM25 hits, for offline evaluation and for exercising the Generate service.
"""

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

from huquqim_ml.common.text import excerpt
from huquqim_ml.corpus import ProvisionRow, verify_corpus
from huquqim_ml.retrieval import Hit

MAX_PASSAGES = 8
MAX_HISTORY_TURNS = 6
MAX_PASSAGE_CHARACTERS = 6000
MAX_INTERVIEW_STEPS = 8
MAX_QUESTIONS = 5
MAX_PROCEDURE_CARDS = 8

Locale = Literal["uz_latn", "uz_cyrl", "ru"]


class Passage(TypedDict):
    provision_version_id: str
    act_title: str
    locator: str
    source_language: str
    text: str


class Turn(TypedDict):
    role: Literal["user", "assistant"]
    text: str


class Fact(TypedDict):
    field: str
    value: str | None


class Condition(TypedDict):
    """The part of a passage that depends on the fact a question asks about."""

    provision_version_id: str
    quote: str


class InterviewStep(TypedDict):
    question: str
    condition: Condition
    answer: str  # the person's words, or "unknown"


class ProcedureCard(TypedDict):
    """Lawyer-approved practical steps (where to submit, what to bring), supplied by Go."""

    card_id: str
    title: str
    text: str


class GenerateRequest(TypedDict):
    request_id: str
    release_id: str
    question: str
    history: list[Turn]
    locale: Locale
    facts: list[Fact]
    domain: str
    passages: list[Passage]
    # Interview mode: present only when Go runs a guided interview.
    desired_outcome: NotRequired[str | None]
    interview: NotRequired[list[InterviewStep]]
    questions_left: NotRequired[int]
    # Plan mode (needs interview mode): present when Go wants an action plan.
    procedure_cards: NotRequired[list[ProcedureCard]]


def is_interview(request: GenerateRequest) -> bool:
    """Interview mode is on when the request carries an ``interview`` list, even an empty one."""
    return "interview" in request


def is_plan(request: GenerateRequest) -> bool:
    """Plan mode is on when the request carries ``procedure_cards``, even an empty list."""
    return "procedure_cards" in request


def passage_from_provision(provision: ProvisionRow, focus: str | None = None) -> Passage:
    """Map a corpus provision to a passage; the text is the exact official text.

    A provision longer than the passage limit is sent as the contiguous excerpt that best
    matches ``focus`` (the search text), so quotes still verify against official words.
    Without ``focus`` such a provision is an error.
    """
    text = provision["source_text"]
    if len(text) > MAX_PASSAGE_CHARACTERS:
        if focus is None:
            raise ValueError(
                f"{provision['provision_version_id']} exceeds {MAX_PASSAGE_CHARACTERS} characters"
            )
        text = excerpt(text, focus, MAX_PASSAGE_CHARACTERS)
    return {
        "provision_version_id": provision["provision_version_id"],
        "act_title": provision["act_title"],
        "locator": provision["article_locator"],
        "source_language": provision["source_language"],
        "text": text,
    }


def read_provisions(corpus: Path) -> dict[str, ProvisionRow]:
    """Return a verified corpus's provisions keyed by ``provision_version_id``."""
    verify_corpus(corpus)
    rows: list[ProvisionRow] = [
        json.loads(line) for line in (corpus / "provisions.jsonl").read_bytes().splitlines()
    ]
    return {row["provision_version_id"]: row for row in rows}


def build_request(
    *,
    request_id: str,
    release_id: str,
    question: str,
    locale: Locale,
    domain: str,
    provisions: dict[str, ProvisionRow],
    hits: Sequence[Hit],
    history: Iterable[Turn] = (),
    facts: Iterable[Fact] = (),
    interview: Iterable[InterviewStep] | None = None,
    desired_outcome: str | None = None,
    questions_left: int = 3,
    procedure_cards: Iterable[ProcedureCard] | None = None,
    excerpt_focus: str | None = None,
) -> GenerateRequest:
    """Build a request whose passages are the hit provisions, in rank order.

    ``excerpt_focus`` (usually the search text) lets an over-long provision be sent as
    its best-matching exact excerpt instead of failing.

    Passing ``interview`` (even empty) builds an interview-mode request; passing
    ``procedure_cards`` as well asks for an action plan.
    """
    if not question.strip():
        raise ValueError("question is empty")
    if not hits:
        raise ValueError("a Generate request needs at least one passage")
    if len(hits) > MAX_PASSAGES:
        raise ValueError(f"at most {MAX_PASSAGES} passages, got {len(hits)}")
    turns = list(history)
    if len(turns) > MAX_HISTORY_TURNS:
        raise ValueError(f"at most {MAX_HISTORY_TURNS} history turns, got {len(turns)}")
    missing = [
        hit.provision_version_id for hit in hits if hit.provision_version_id not in provisions
    ]
    if missing:
        raise ValueError(f"hits are not in the corpus: {missing}")
    request: GenerateRequest = {
        "request_id": request_id,
        "release_id": release_id,
        "question": question,
        "history": turns,
        "locale": locale,
        "facts": list(facts),
        "domain": domain,
        "passages": [
            passage_from_provision(provisions[hit.provision_version_id], excerpt_focus)
            for hit in sorted(hits, key=lambda hit: hit.rank)
        ],
    }
    if interview is not None:
        steps = list(interview)
        if len(steps) > MAX_INTERVIEW_STEPS:
            raise ValueError(f"at most {MAX_INTERVIEW_STEPS} interview steps, got {len(steps)}")
        if not 0 <= questions_left <= MAX_QUESTIONS:
            raise ValueError(f"questions_left must be 0 to {MAX_QUESTIONS}, got {questions_left}")
        request["interview"] = steps
        request["desired_outcome"] = desired_outcome
        request["questions_left"] = questions_left
    elif desired_outcome is not None or procedure_cards is not None:
        raise ValueError("desired_outcome and procedure_cards need interview mode")
    if procedure_cards is not None:
        cards = list(procedure_cards)
        if len(cards) > MAX_PROCEDURE_CARDS:
            raise ValueError(f"at most {MAX_PROCEDURE_CARDS} procedure cards, got {len(cards)}")
        ids = [card["card_id"] for card in cards]
        if len(set(ids)) != len(ids) or set(ids) & {
            p["provision_version_id"] for p in request["passages"]
        }:
            raise ValueError(
                "procedure card IDs must be distinct from each other and from passages"
            )
        request["procedure_cards"] = cards
    return request
