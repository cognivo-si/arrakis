from pathlib import Path
from typing import Any

import pytest

from huquqim_ml.common.text import excerpt
from huquqim_ml.generate.conformance import build_cases, check, dumps
from huquqim_ml.generate.verify import VERIFIER_VERSION

COMMITTED = Path(__file__).parents[2] / "src/huquqim_ml/contracts/verifier_cases.json"
CASES = build_cases()


@pytest.mark.parametrize("case", CASES["cases"], ids=lambda case: case["id"])
def test_the_python_verifier_gives_each_expected_verdict(case: dict[str, Any]) -> None:
    assert check(case) == case["expected"]


@pytest.mark.parametrize("case", CASES["excerpt_cases"], ids=lambda case: case["id"])
def test_each_excerpt_case_holds(case: dict[str, Any]) -> None:
    piece = excerpt(case["text"], case["focus"], case["limit"])
    assert piece == case["expected"] and piece in case["text"] and len(piece) <= case["limit"]


def test_the_file_go_vendors_is_current() -> None:
    assert COMMITTED.read_text(encoding="utf-8") == dumps(CASES), (
        "regenerate: python -m huquqim_ml.generate.conformance " + str(COMMITTED)
    )
    assert CASES["verifier_version"] == VERIFIER_VERSION


def test_every_drop_reason_has_a_case() -> None:
    seen = {reason for case in CASES["cases"] for reason in case["expected"]["dropped"]}
    seen |= {case["expected"]["follow_up_dropped"] for case in CASES["cases"]} - {None}
    seen |= {reason for case in CASES["cases"] for reason in case["expected"]["plan_dropped"]}
    assert {
        "unknown_passage",
        "short_quote",
        "quote_not_found",
        "apostrophe_mismatch",
        "unsupported_number",
        "unsupported_certainty",
        "already_asked",
        "budget_spent",
        "empty_option",
        "no_answer",
    } <= seen
