"""Load labeled evaluation cases (``contracts/eval_case.schema.json``) from JSON Lines."""

import json
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

from jsonschema import Draft7Validator
from referencing import Registry, Resource

from huquqim_ml.analyze.mentions import Mention
from huquqim_ml.common.io import sha256_hex
from huquqim_ml.contracts import load_schema
from huquqim_ml.generate.request import Fact, Locale


class ExpectedAnalysis(TypedDict, total=False):
    journey: str
    domain: str
    mentions: list[Mention]


class AnalysisCase(TypedDict):
    expected: ExpectedAnalysis
    history: NotRequired[list[dict[str, str]]]
    facts: NotRequired[list[Fact]]


class BenchmarkLabel(TypedDict):
    family_id: str
    split: Literal["dev", "test"]
    input_locale: Locale
    journey: Literal["purchase", "wages", "other"]


class EvalCase(TypedDict):
    analysis: NotRequired[AnalysisCase]
    benchmark: NotRequired[BenchmarkLabel]
    id: str
    question: str
    locale: Locale
    domain: str
    required_provisions: NotRequired[list[str]]
    evidence_groups: NotRequired[list[list[str]]]
    expected_outcome: Literal["answer", "limited", "professional_help"]
    reviewed_by: str | None


def evidence_groups(case: EvalCase) -> list[list[str]]:
    """Treat each legacy provision as its own obligation."""
    if "evidence_groups" in case:
        return case["evidence_groups"]
    return [[pid] for pid in case["required_provisions"]]


def load_cases(path: Path) -> tuple[list[EvalCase], str]:
    """Return the validated cases in file order and the file's SHA-256."""
    content = path.read_bytes()
    registry = Registry().with_resource(
        "analyze.schema.json", Resource.from_contents(load_schema("analyze"))
    )
    validator = Draft7Validator(load_schema("eval_case"), registry=registry)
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
        if "analysis" in case:
            analysis = case["analysis"]
            supplied = {fact["field"] for fact in analysis.get("facts", [])}
            for mention in analysis["expected"].get("mentions", []):
                if not 0 <= mention["start"] < mention["end"] <= len(case["question"]):
                    raise ValueError(
                        f"{path.name} line {number}: mention span outside question or empty"
                    )
                if mention["field"] in supplied:
                    raise ValueError(
                        f"{path.name} line {number}: expected mention for supplied field"
                    )
        if case["id"] in seen:
            raise ValueError(f"{path.name} line {number}: duplicate case id {case['id']}")
        seen.add(case["id"])
        cases.append(case)
    if not cases:
        raise ValueError(f"{path.name} has no cases")
    return cases, sha256_hex(content)
