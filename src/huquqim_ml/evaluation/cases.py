"""Load labeled evaluation cases (``contracts/eval_case.schema.json``) from JSON Lines."""

import json
from pathlib import Path
from typing import Literal, TypedDict

from jsonschema import Draft7Validator

from huquqim_ml.common.io import sha256_hex
from huquqim_ml.contracts import load_schema
from huquqim_ml.generate.request import Locale


class EvalCase(TypedDict):
    id: str
    question: str
    locale: Locale
    domain: str
    required_provisions: list[str]
    expected_outcome: Literal["answer", "limited", "professional_help"]
    reviewed_by: str | None


def load_cases(path: Path) -> tuple[list[EvalCase], str]:
    """Return the validated cases in file order and the file's SHA-256."""
    content = path.read_bytes()
    validator = Draft7Validator(load_schema("eval_case"))
    cases: list[EvalCase] = []
    seen: set[str] = set()
    for number, line in enumerate(content.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            case = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path.name} line {number}: not JSON ({error.msg})") from None
        problems = sorted(e.message for e in validator.iter_errors(case))
        if problems:
            raise ValueError(f"{path.name} line {number}: {problems[0]}")
        if case["id"] in seen:
            raise ValueError(f"{path.name} line {number}: duplicate case id {case['id']}")
        seen.add(case["id"])
        cases.append(case)
    if not cases:
        raise ValueError(f"{path.name} has no cases")
    return cases, sha256_hex(content)
