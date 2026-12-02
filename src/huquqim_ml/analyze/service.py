"""Journey, domain and candidate retrieval for Analyze requests."""

from collections.abc import Callable
from typing import Any, TypedDict

from jsonschema import Draft7Validator

from huquqim_ml.analyze.mentions import Mention, extract_mentions
from huquqim_ml.analyze.topics import classify
from huquqim_ml.contracts import definition
from huquqim_ml.retrieval import Bm25Index
from huquqim_ml.retrieval.release import ReleaseIndex
from huquqim_ml.retrieval.scopes import JourneyScopeUnavailable, supported_journey

_REQUEST = Draft7Validator(definition("analyze", "AnalyzeRequest"))


class InvalidAnalyzeRequest(ValueError):
    pass


class ReleaseUnavailable(ValueError):
    pass


class TextAnalysis(TypedDict):
    journey: str
    domain: str
    mentions: list[Mention]


def analyze_text(
    question: str, history: list[dict[str, str]], supplied_fields: set[str]
) -> TextAnalysis:
    """Predict labels from request inputs, independently of candidate retrieval."""
    journey, domain = classify(question, history)
    return TextAnalysis(
        journey=journey, domain=domain, mentions=extract_mentions(question, supplied_fields)
    )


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
    analysis = analyze_text(
        question,
        request.get("history", []),
        {fact["field"] for fact in request["facts"]},
    )
    journey = supported_journey(analysis["journey"])
    # Draft 7 accepts integral JSON numbers such as 2.0 for an integer field.
    top_k = int(request.get("top_k", 10))
    try:
        if isinstance(index, ReleaseIndex):
            hits = index.search(question, top_k, checkpoint=checkpoint, journey=journey)
        else:
            hits = index.search(
                question, top_k, round_scores=False, checkpoint=checkpoint, journey=journey
            )
    except JourneyScopeUnavailable as error:
        raise ReleaseUnavailable(f"RELEASE_UNAVAILABLE: {error}") from error
    return {
        "request_id": request["request_id"],
        "release_id": request["release_id"],
        "retrieval_revision": revision,
        **analysis,
        "candidates": [
            {"provision_version_id": hit.provision_version_id, "score": hit.score} for hit in hits
        ],
    }
