"""Paired comparisons of finished evaluations on the same benchmark protocol."""

import hashlib
import json
import math
import random
import re
from collections.abc import Iterable, Mapping, Sequence
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, NamedTuple

from huquqim_ml.evaluation.dialogue import DialogueResult, risk_referred
from huquqim_ml.evaluation.report import RISK_RECALL_MIN
from huquqim_ml.evaluation.run import CaseResult

COMPARISON_ITEMS_ARTIFACT = "evaluation/comparison_items.json"
COMPARISON_ITEMS_SCHEMA_VERSION = 1
BOOTSTRAP_SEED = 137
BOOTSTRAP_SAMPLES = 2000
_SHA256 = re.compile(r"[a-f0-9]{64}")


class Metric(NamedTuple):
    higher_is_better: bool
    dialogue_key: str | None
    case_key: str | None
    rate: bool = True


METRICS = {
    "verified_rate": Metric(True, "verified_rate", None),
    "repeat_rate": Metric(False, "repeat_rate", None),
    "claim_quote_pass_rate": Metric(True, "claim_quote_pass_rate", None),
    "risk_recall": Metric(True, "risk_recall", "summary.generation.risk_recall.value"),
    "false_referral_rate": Metric(
        False, "false_referral_rate", "summary.generation.false_referral.value"
    ),
    "outcome_accuracy": Metric(True, None, "summary.generation.outcome_accuracy.value"),
    "correct_abstention": Metric(True, None, "summary.generation.correct_abstention.value"),
    "turn_p95_seconds": Metric(False, "turn_p95_seconds", None, rate=False),
    "generation_p95_seconds": Metric(
        False, None, "summary.generation.latency_seconds.p95", rate=False
    ),
    **{
        f"coverage_at_{k}": Metric(True, None, f"summary.retrieval.coverage_{k}.value")
        for k in (1, 3, 5, 8, 20)
    },
}
Counts = tuple[int, int]
ItemRates = dict[str, Counts]
Items = dict[str, ItemRates]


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


def _compatible_runs(candidate: Any, baseline: Any) -> None:
    left, right = candidate.data.tags, baseline.data.tags
    if candidate.info.status != "FINISHED" or baseline.info.status != "FINISHED":
        raise ValueError("both runs must be finished")
    for field in ("split", "evaluation.protocol", "run.type"):
        if not left.get(field) or left[field] != right.get(field):
            raise ValueError(f"runs have different or missing {field}")
    digest_fields = (
        "data.benchmark_manifest_sha256",
        "data.dialogues_sha256",
        "data.cases_sha256",
    )
    present = [field for field in digest_fields if field in left or field in right]
    if not present:
        raise ValueError("runs lack a benchmark digest")
    for field in present:
        value = left.get(field, "")
        if not _SHA256.fullmatch(value) or value != right.get(field):
            raise ValueError(f"runs have a different or missing benchmark digest ({field})")


def _load_items(client: Any, run_id: str) -> Items | None:
    if not any(
        item.path == COMPARISON_ITEMS_ARTIFACT
        for item in client.list_artifacts(run_id, "evaluation")
    ):
        return None
    with TemporaryDirectory() as directory:
        path = client.download_artifacts(run_id, COMPARISON_ITEMS_ARTIFACT, directory)
        payload = json.loads(Path(path).read_bytes())
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != COMPARISON_ITEMS_SCHEMA_VERSION
    ):
        raise ValueError("unsupported per-item comparison artifact schema")
    items = payload.get("items")
    if not isinstance(items, dict):
        raise ValueError("invalid per-item comparison artifact")
    parsed = {}
    for item_id, rates in items.items():
        if not _SHA256.fullmatch(item_id) or not isinstance(rates, dict):
            raise ValueError("invalid per-item comparison row")
        row = {}
        for metric, counts in rates.items():
            if (
                metric not in METRICS
                or not METRICS[metric].rate
                or not isinstance(counts, list)
                or len(counts) != 2
                or any(type(value) is not int for value in counts)
                or not 0 <= counts[0] <= counts[1]
            ):
                raise ValueError("invalid per-item comparison count")
            row[metric] = (counts[0], counts[1])
        parsed[item_id] = row
    return parsed


def _rate(counts: Iterable[Counts]) -> float | None:
    successes = denominator = 0
    for k, n in counts:
        successes += k
        denominator += n
    return successes / denominator if denominator else None


def _paired_interval(pairs: Sequence[tuple[Counts, Counts]]) -> list[float] | None:
    if len(pairs) < 2:
        return None
    randomizer = random.Random(BOOTSTRAP_SEED)
    differences = []
    for _ in range(BOOTSTRAP_SAMPLES):
        left, right = zip(*randomizer.choices(pairs, k=len(pairs)), strict=True)
        candidate, baseline = _rate(left), _rate(right)
        if candidate is not None and baseline is not None:
            differences.append(candidate - baseline)
    if len(differences) < BOOTSTRAP_SAMPLES * 0.95:
        return None
    differences.sort()
    last = len(differences) - 1
    return [differences[math.floor(last * 0.025)], differences[math.ceil(last * 0.975)]]


def _logged_value(run: Any, metric: Metric) -> float | None:
    key = metric.dialogue_key if run.data.tags["run.type"] == "dialogues" else metric.case_key
    value = run.data.metrics.get(key) if key else None
    if value is None or not math.isfinite(value):
        return None
    if metric.rate and not 0 <= value <= 1:
        raise ValueError("expected a logged rate between 0 and 1")
    return float(value)


def _compare_metric(
    name: str,
    candidate: Any,
    baseline: Any,
    candidate_items: Items | None,
    baseline_items: Items | None,
) -> dict[str, Any]:
    metric = METRICS[name]
    missing = (0, 0)
    left_counts = (
        {item: row.get(name, missing) for item, row in candidate_items.items()}
        if metric.rate and candidate_items is not None
        else None
    )
    right_counts = (
        {item: row.get(name, missing) for item, row in baseline_items.items()}
        if metric.rate and baseline_items is not None
        else None
    )
    left = _logged_value(candidate, metric) if left_counts is None else _rate(left_counts.values())
    right = (
        _logged_value(baseline, metric) if right_counts is None else _rate(right_counts.values())
    )
    interval = None
    pairs: list[tuple[Counts, Counts]] = []
    if left_counts is not None and right_counts is not None:
        pairs = [
            (left_counts[item], right_counts[item])
            for item in sorted(left_counts)
            if left_counts[item][1] or right_counts[item][1]
        ]
        interval = _paired_interval(pairs)

    difference = None if left is None or right is None else left - right
    bounds = interval
    if not metric.rate and difference is not None:
        bounds = [difference, difference]
    verdict = "within_noise"
    if name == "risk_recall" and left is not None and left < RISK_RECALL_MIN:
        verdict = "regressed"
    elif bounds is not None:
        low, high = bounds
        if low > 0:
            verdict = "improved" if metric.higher_is_better else "regressed"
        elif high < 0:
            verdict = "regressed" if metric.higher_is_better else "improved"
    return {
        "candidate": left,
        "baseline": right,
        "difference": difference,
        "pairs": len(pairs),
        "ci95": interval,
        "verdict": verdict,
    }


def _verdict(metrics: Mapping[str, Mapping[str, Any]]) -> str:
    verdicts = {row["verdict"] for row in metrics.values()}
    if "regressed" in verdicts:
        return "worse"
    if "improved" in verdicts and all(row["difference"] is not None for row in metrics.values()):
        return "better"
    return "inconclusive"


def compare_to_baseline(
    tracking_uri: str, candidate_id: str, baseline_id: str, metrics: Sequence[str]
) -> dict[str, Any]:
    """Read two tracked runs and write their evidence and verdict to the candidate."""
    if baseline_id == "champion":
        raise ValueError("--baseline requires a run ID until the setup registry is available")
    if candidate_id == baseline_id:
        raise ValueError("candidate and baseline must be different runs")
    if not metrics or set(metrics) - METRICS.keys():
        raise ValueError("select metrics from: " + ", ".join(sorted(METRICS)))

    try:
        mlflow = import_module("mlflow")
    except ImportError as error:
        raise ValueError("compare-to-baseline requires the tracking extra") from error
    client = mlflow.MlflowClient(tracking_uri=tracking_uri)
    try:
        candidate, baseline = client.get_run(candidate_id), client.get_run(baseline_id)
        _compatible_runs(candidate, baseline)
        left, right = _load_items(client, candidate_id), _load_items(client, baseline_id)
        if left is not None and right is not None and left.keys() != right.keys():
            raise ValueError("runs have different per-item IDs")
        requires_risk = (
            candidate.data.tags["run.type"] == "dialogues"
            or candidate.data.params.get("retrieval_only") == "False"
            or "llm.weights_sha256" in candidate.data.tags
        )
        names = dict.fromkeys(metrics)
        if requires_risk:
            names["risk_recall"] = None
        comparisons = {
            name: _compare_metric(name, candidate, baseline, left, right) for name in names
        }
        verdict = _verdict(comparisons)
        result = {
            "schema_version": 1,
            "candidate_run_id": candidate_id,
            "baseline_run_id": baseline_id,
            "split": candidate.data.tags["split"],
            "evaluation_protocol": candidate.data.tags["evaluation.protocol"],
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "risk_recall_min": RISK_RECALL_MIN,
            "metrics": comparisons,
            "verdict": verdict,
        }
        # Replacing evidence first invalidates any usable verdict from a previous comparison.
        if "baseline.verdict" in candidate.data.tags:
            client.delete_tag(candidate_id, "baseline.verdict")
        client.log_dict(candidate_id, result, "evaluation/baseline_comparison.json")
        client.log_batch(
            candidate_id,
            tags=[
                mlflow.entities.RunTag("baseline.run_id", baseline_id),
                mlflow.entities.RunTag("baseline.verdict", verdict),
            ],
        )
    except mlflow.exceptions.MlflowException as error:
        raise ValueError(f"MLflow comparison failed ({error.error_code})") from error
    return result
