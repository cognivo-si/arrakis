"""Shared rates and nearest-rank percentiles for evaluation summaries."""

import math
from collections.abc import Sequence


def rate(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def counted_rate(part: int, whole: int) -> dict[str, int | float | None]:
    return {"value": rate(part, whole), "n": whole}


def percentile(
    sorted_values: Sequence[float], percent: int, *, digits: int | None = None
) -> float | None:
    """Nearest-rank percentile of sorted observations, optionally rounded for display."""
    if not sorted_values:
        return None
    value = sorted_values[max(1, math.ceil(percent / 100 * len(sorted_values))) - 1]
    return value if digits is None else round(value, digits)
