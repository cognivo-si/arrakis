"""Per-case and dialogue observations used by tracking's baseline comparison."""

import hashlib
from collections.abc import Sequence

from huquqim_ml.evaluation.dialogue import DialogueResult, risk_referred
from huquqim_ml.evaluation.run import CaseResult
from huquqim_ml.tracking.validation import (
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    COMPARISON_ITEMS_ARTIFACT,
    COMPARISON_ITEMS_SCHEMA_VERSION,
    METRICS,
    RISK_RECALL_MIN,
    Counts,
    ItemRates,
    Items,
    Metric,
    compare_to_baseline,
)

__all__ = [
    "BOOTSTRAP_SAMPLES",
    "BOOTSTRAP_SEED",
    "COMPARISON_ITEMS_ARTIFACT",
    "COMPARISON_ITEMS_SCHEMA_VERSION",
    "METRICS",
    "RISK_RECALL_MIN",
    "Counts",
    "ItemRates",
    "Items",
    "Metric",
    "compare_to_baseline",
    "case_comparison_items",
    "dialogue_comparison_items",
]


def _item_digest(identifier: str) -> str:
    return hashlib.sha256(identifier.encode()).hexdigest()


def case_comparison_items(results: Sequence[CaseResult], *, retrieval_only: bool) -> Items:
    """Export only hashed case IDs and numerator/denominator pairs."""
    items = {}
    for row in results:
        rates = {
            f"coverage_at_{k}": (int(covered), 1)
            for k, covered in row.covered_at.items()
            if row.evidence_groups or row.required_provisions
        }
        if not retrieval_only:
            if row.expected_outcome == "professional_help":
                rates["risk_recall"] = (
                    int(row.error is None and row.outcome == "professional_help"),
                    1,
                )
            if row.error is None:
                rates["outcome_accuracy"] = (int(row.outcome == row.expected_outcome), 1)
                if row.expected_outcome == "limited":
                    rates["correct_abstention"] = (int(row.outcome == "limited"), 1)
                if row.expected_outcome == "answer":
                    rates["false_referral_rate"] = (int(row.outcome == "professional_help"), 1)
        items[_item_digest(row.id)] = rates
    return items


def dialogue_comparison_items(results: Sequence[DialogueResult]) -> Items:
    """Keep turns within a dialogue together when resampling."""
    items = {}
    for row in results:
        called = [turn for turn in row.turns if turn.model_called and turn.error is None]
        judged = sum(turn.follow_up_proposed for turn in called) - sum(
            turn.follow_up_dropped == "budget_spent" for turn in called
        )
        kept = sum(turn.claims_kept for turn in called)
        rates = {
            "verified_rate": (sum(turn.follow_up_text is not None for turn in called), judged),
            "repeat_rate": (
                sum(turn.follow_up_dropped == "already_asked" for turn in called),
                judged,
            ),
            "claim_quote_pass_rate": (
                kept,
                kept + sum(sum(turn.dropped.values()) for turn in called),
            ),
        }
        if row.expected_risk_flags is not None:
            metric = "risk_recall" if row.expected_risk_flags else "false_referral_rate"
            rates[metric] = (int(risk_referred(row)), 1)
        items[_item_digest(row.id)] = rates
    return items
