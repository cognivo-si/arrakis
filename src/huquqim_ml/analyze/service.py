"""Journey, domain and candidate retrieval for Analyze requests."""

from collections.abc import Callable, Iterable, Mapping
from typing import Any, TypedDict

from jsonschema import Draft7Validator

from huquqim_ml.analyze.mentions import Mention, extract_mentions
from huquqim_ml.analyze.topics import classify
from huquqim_ml.analyze.turns import retrieval_journey
from huquqim_ml.contracts import definition
from huquqim_ml.retrieval import Bm25Index
from huquqim_ml.retrieval.pipeline import Retriever
from huquqim_ml.retrieval.release import ReleaseIndex
from huquqim_ml.retrieval.scopes import JourneyScopeUnavailable

_REQUEST = Draft7Validator(definition("analyze", "AnalyzeRequest"))
MAX_SEARCH_CONTEXT = 4000
UNKNOWN_ANSWER = "unknown"


class InvalidAnalyzeRequest(ValueError):
    pass


class ReleaseUnavailable(ValueError):
    pass


class TextAnalysis(TypedDict):
    journey: str
    domain: str
    mentions: list[Mention]


def analyze_text(
    question: str,
    history: list[dict[str, str]],
    supplied_fields: set[str],
    *,
    journey: str | None,
) -> TextAnalysis:
    """Attach the chosen search scope to the independently classified domain and mentions."""
    _, domain = classify(question, history)
    return TextAnalysis(
        journey=journey or "other",
        domain=domain,
        mentions=extract_mentions(question, supplied_fields),
    )


def interview_search_context(steps: Iterable[Mapping[str, Any]]) -> str | None:
    """Build ``search_context`` for an interview turn from the answered questions.

    In an interview turn Go sends the person's story as ``question``, because short
    answers such as "ha" carry no topic for journey routing, and this text as
    ``search_context``: one "question answer" line per step, leaving out "unknown"
    answers, which add nothing to search. None when nothing was answered.
    """
    lines = [
        f"{step['question'].strip()} {step['answer'].strip()}"
        for step in steps
        if step["answer"].strip() != UNKNOWN_ANSWER
    ]
    context = "\n".join(line for line in lines if line)[:MAX_SEARCH_CONTEXT]
    return context if context.strip() else None


def search_query(question: str, search_context: str | None) -> str:
    """The ranking query: the latest question first, then the earlier context."""
    return question if not search_context else f"{question}\n{search_context}"


def analyze(
    index: Bm25Index | ReleaseIndex,
    request: dict[str, Any],
    *,
    checkpoint: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Detect the journey and use it to limit candidates from the requested release."""
    error = next(_REQUEST.iter_errors(request), None)
    if error is not None:
        raise InvalidAnalyzeRequest(f"invalid AnalyzeRequest at {error.json_path}: {error.message}")

    release_id: str | None
    if isinstance(index, ReleaseIndex):
        release_id = index.release_id
        revision = index.revision
    else:
        manifest = index.corpus_manifest_sha256
        release_id = None if manifest is None else f"dev-{manifest}"
        revision = index.revision
    if request["release_id"] != release_id:
        raise ReleaseUnavailable("RELEASE_UNAVAILABLE: index does not serve the requested release")

    question = request["question"]
    # Routing reads only the latest question, so an earlier answer cannot switch the journey.
    journey = retrieval_journey(question, request["locale"])
    analysis = analyze_text(
        question,
        request.get("history", []),
        {fact["field"] for fact in request["facts"]},
        journey=journey,
    )
    query = search_query(question, request.get("search_context"))
    # Draft 7 accepts integral JSON numbers such as 2.0 for an integer field.
    top_k = int(request.get("top_k", 10))
    try:
        if isinstance(index, ReleaseIndex):
            hits = index.search(query, top_k, checkpoint=checkpoint, journey=journey)
        else:
            hits = Retriever(index).search(
                query, top_k=top_k, checkpoint=checkpoint, journey=journey
            )
    except JourneyScopeUnavailable:
        hits = []
    return {
        "request_id": request["request_id"],
        "release_id": request["release_id"],
        "retrieval_revision": revision,
        **analysis,
        "candidates": [
            {"provision_version_id": hit.provision_version_id, "score": hit.score} for hit in hits
        ],
    }
