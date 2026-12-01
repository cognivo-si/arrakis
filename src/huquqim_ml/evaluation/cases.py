"""Load labeled evaluation cases (``contracts/eval_case.schema.json``) from JSON Lines."""

import json
import re
import warnings
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

from jsonschema import Draft7Validator
from referencing import Registry, Resource

from huquqim_ml.analyze.mentions import Mention
from huquqim_ml.common.io import sha256_hex
from huquqim_ml.contracts import load_schema
from huquqim_ml.generate.request import Fact, Locale

_SUPERSCRIPTS = "⁰¹²³⁴⁵⁶⁷⁸⁹"
_ARTICLE_NUMBER = rf"[0-9]+(?:\.[0-9]+|[{_SUPERSCRIPTS}]+)?"
_UZBEK_ARTICLE = re.compile(
    rf"(?<![\w.])({_ARTICLE_NUMBER})\s*[-‐‑‒–—−]?\s*(?:modda|модда)[^\W\d_]*\b",
    re.IGNORECASE,
)
_ARTICLE_LIST = re.compile(
    rf"\b(?:стать[а-яё]+|статей|ст\.|articles?)\s*№?\s*"
    rf"({_ARTICLE_NUMBER}(?:\s*(?:,|и\b|или\b|and\b|or\b)\s*{_ARTICLE_NUMBER})*)"
    r"(?!\w|\.[0-9])",
    re.IGNORECASE,
)
_SUPERSCRIPT_DIGITS = str.maketrans(_SUPERSCRIPTS, "0123456789")


class EvidenceArticleWarning(UserWarning):
    """An explicit article reference may reveal a labeled retrieval target."""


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


def _labeled_article_mentions(case: EvalCase) -> set[str]:
    articles = set()
    for group in evidence_groups(case):
        for pid in group:
            # Local LexUZ IDs end with the article ID, e.g. lexuz:-6257288:uz_latn:0:153.
            if pid.startswith("lexuz:") and pid.count(":") == 4:
                articles.add(pid.rsplit(":", 1)[1])
    if not articles:
        return set()

    question = case["question"]
    cited = _UZBEK_ARTICLE.findall(question)
    for article_list in _ARTICLE_LIST.findall(question):
        cited.extend(re.findall(_ARTICLE_NUMBER, article_list))
    normalized = {
        re.sub(
            rf"[{_SUPERSCRIPTS}]+",
            lambda match: "." + match.group().translate(_SUPERSCRIPT_DIGITS),
            citation,
        )
        for citation in cited
    }
    return articles.intersection(normalized)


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
        cited = _labeled_article_mentions(case)
        if cited:
            articles = ", ".join(sorted(cited))
            warnings.warn(
                f"{path.name} line {number} ({case['id']}): "
                f"question cites labeled evidence article number(s): {articles}",
                EvidenceArticleWarning,
                stacklevel=2,
            )
        seen.add(case["id"])
        cases.append(case)
    if not cases:
        raise ValueError(f"{path.name} has no cases")
    return cases, sha256_hex(content)
