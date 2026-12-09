"""Summarize coverage and compare metrics across tracked runs."""

from collections.abc import Mapping, Sequence
from importlib import import_module
from typing import Any


def coverage_metrics(
    results: Sequence[Any], cutoffs: Sequence[int] = (1, 5, 20)
) -> dict[str, float]:
    """Evidence coverage at each cutoff as count and denominator, overall and per slice.

    Slices: input language and journey (benchmark labels), and reviewed vs unreviewed
    labels. Reuses each case's ``covered_at``; only answerable cases count.
    """
    groups: dict[str, list[Any]] = {"all": []}
    for result in results:
        if not (result.evidence_groups or result.required_provisions):
            continue
        label = result.benchmark or {}
        keys = [
            "all",
            f"input_locale.{label.get('input_locale', 'unlabeled')}",
            f"journey.{label.get('journey', 'unlabeled')}",
            f"labels.{'reviewed' if result.reviewed else 'unreviewed'}",
        ]
        for key in keys:
            groups.setdefault(key, []).append(result)
    metrics: dict[str, float] = {}
    for key, members in sorted(groups.items()):
        for cutoff in cutoffs:
            scored = [r for r in members if cutoff in r.covered_at]
            covered = sum(r.covered_at[cutoff] for r in scored)
            metrics[f"coverage_at_{cutoff}.{key}.count"] = covered
            metrics[f"coverage_at_{cutoff}.{key}.denominator"] = len(scored)
    return metrics


def flatten_metrics(summary: Mapping[str, Any], prefix: str = "") -> dict[str, float]:
    """Numeric leaves of a report summary as ``a.b.c`` metrics; text and lists are skipped."""
    flat: dict[str, float] = {}
    for key, value in summary.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat |= flatten_metrics(value, f"{name}.")
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            flat[name] = float(value)
        elif isinstance(value, bool):
            flat[name] = float(value)
    return flat


def compare_runs(tracking_uri: str, run_ids: Sequence[str], prefix: str = "") -> dict[str, Any]:
    """Side-by-side params and metrics of several runs (metrics filtered by ``prefix``)."""
    module = import_module("mlflow")
    client = module.MlflowClient(tracking_uri=tracking_uri)
    runs = [client.get_run(run_id) for run_id in run_ids]
    metric_names = sorted(
        {name for run in runs for name in run.data.metrics if name.startswith(prefix)}
    )
    param_names = sorted({name for run in runs for name in run.data.params})
    differing = [
        name for name in param_names if len({run.data.params.get(name) for run in runs}) > 1
    ]
    return {
        "runs": [{"run_id": run.info.run_id, "name": run.info.run_name} for run in runs],
        "differing_params": {
            name: [run.data.params.get(name) for run in runs] for name in differing
        },
        "metrics": {name: [run.data.metrics.get(name) for run in runs] for name in metric_names},
    }
