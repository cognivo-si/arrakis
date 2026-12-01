"""Journey, domain and candidate retrieval for local Analyze requests."""

from typing import Any, TypedDict

from jsonschema import Draft7Validator

from huquqim_ml.analyze.mentions import Mention, extract_mentions
from huquqim_ml.analyze.topics import classify
from huquqim_ml.contracts import definition
from huquqim_ml.retrieval import Bm25Index

_REQUEST = Draft7Validator(definition("analyze", "AnalyzeRequest"))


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


def analyze(index: Bm25Index, request: dict[str, Any]) -> dict[str, Any]:
    """Retrieve candidates from the requested development release using the question alone."""
    error = next(_REQUEST.iter_errors(request), None)
    if error is not None:
        raise ValueError(f"invalid AnalyzeRequest at {error.json_path}: {error.message}")
    manifest = index.corpus_manifest_sha256
    if manifest is None or request["release_id"] != f"dev-{manifest}":
        raise ValueError("RELEASE_UNAVAILABLE: index does not serve the requested release")

    # Draft 7 accepts integral JSON numbers such as 2.0 for an integer field.
    top_k = int(request.get("top_k", 10))
    hits = index.search(request["question"], top_k, round_scores=False)
    return {
        "request_id": request["request_id"],
        "release_id": request["release_id"],
        "retrieval_revision": f"bm25-v1-{index.analyzer}",
        **analyze_text(
            request["question"],
            request.get("history", []),
            {fact["field"] for fact in request["facts"]},
        ),
        "candidates": [
            {"provision_version_id": hit.provision_version_id, "score": hit.score} for hit in hits
        ],
    }
