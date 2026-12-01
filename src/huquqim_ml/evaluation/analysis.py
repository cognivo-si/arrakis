"""Metrics for the explicitly labeled parts of Analyze's text predictions."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from huquqim_ml.analyze.mentions import Mention
from huquqim_ml.analyze.service import TextAnalysis
from huquqim_ml.evaluation.cases import ExpectedAnalysis


@dataclass(frozen=True)
class AnalysisResult:
    expected: ExpectedAnalysis
    predicted: TextAnalysis


def _rate(hits: int, total: int) -> dict[str, int | float | None]:
    return {"value": round(hits / total, 4) if total else None, "n": total}


def _mention_keys(mentions: list[Mention]) -> set[tuple[str, str, int, int]]:
    return {(m["field"], m["value"], m["start"], m["end"]) for m in mentions}


def summarize_analysis(results: Sequence[AnalysisResult]) -> dict[str, Any]:
    journeys = [
        (r.expected["journey"], r.predicted["journey"]) for r in results if "journey" in r.expected
    ]
    domains = [
        (r.expected["domain"], r.predicted["domain"]) for r in results if "domain" in r.expected
    ]
    by_journey = {}
    for label in ("purchase", "wages", "other"):
        correct = sum(expected == predicted == label for expected, predicted in journeys)
        by_journey[label] = {
            "precision": _rate(correct, sum(predicted == label for _, predicted in journeys)),
            "recall": _rate(correct, sum(expected == label for expected, _ in journeys)),
        }

    exact = predicted_count = expected_count = labeled_cases = 0
    for result in results:
        if "mentions" in result.expected:
            expected_mentions = _mention_keys(result.expected["mentions"])
            predicted_mentions = _mention_keys(result.predicted["mentions"])
            exact += len(expected_mentions & predicted_mentions)
            expected_count += len(expected_mentions)
            predicted_count += len(predicted_mentions)
            labeled_cases += 1
    return {
        "cases": len(results),
        "journey_accuracy": _rate(sum(e == p for e, p in journeys), len(journeys)),
        "domain_accuracy": _rate(sum(e == p for e, p in domains), len(domains)),
        "by_journey": by_journey,
        "mentions": {
            "labeled_cases": labeled_cases,
            "exact_matches": exact,
            "precision": _rate(exact, predicted_count),
            "recall": _rate(exact, expected_count),
        },
    }
