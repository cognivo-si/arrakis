"""Run labeled cases through retrieval and, optionally, a model plus the citation check."""

import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from huquqim_ml.analyze.service import analyze_text
from huquqim_ml.evaluation.analysis import AnalysisResult
from huquqim_ml.evaluation.cases import BenchmarkLabel, EvalCase, evidence_groups
from huquqim_ml.generate import Completer, build_request, generate, read_provisions
from huquqim_ml.retrieval import DEFAULT_ANALYZER, DEFAULT_TOP_K, Bm25Index

COVERAGE_AT = (1, 3, 5, 8)
WARM_UP_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["ok"],
    "properties": {"ok": {"type": "boolean"}},
}


@dataclass(frozen=True)
class CaseResult:
    id: str
    expected_outcome: str
    reviewed: bool
    required_provisions: list[str]
    retrieved: list[str]
    covered_at: dict[int, bool]
    model_called: bool = False
    outcome: str | None = None
    claims_kept: int = 0
    dropped: dict[str, int] = field(default_factory=dict)
    risk_flags: list[str] = field(default_factory=list)
    invalid: str | None = None
    seconds: float | None = None
    first_token_seconds: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    error: str | None = None
    analysis: AnalysisResult | None = None
    evidence_groups: list[list[str]] | None = None
    benchmark: BenchmarkLabel | None = None
    answer_locale: str | None = None


@dataclass(frozen=True)
class EvaluationRun:
    results: list[CaseResult]
    corpus_manifest_sha256: str
    warmup_seconds: float | None = None


def evaluate(
    corpus: Path,
    cases: Sequence[EvalCase],
    *,
    top_k: int = DEFAULT_TOP_K,
    analyzer: str = DEFAULT_ANALYZER,
    completer: Completer | None = None,
    expected_corpus_manifest_sha256: str | None = None,
) -> EvaluationRun:
    """Score every case against the corpus.

    Without a ``completer``, score retrieval and any labeled Analyze outputs.
    With a model, a case with no matching provision is ``limited`` without calling it.
    One untimed warm-up call comes first, so a cold model does not inflate the
    first case; its duration is reported separately.
    """
    index = Bm25Index.from_corpus(corpus, analyzer)
    manifest = index.corpus_manifest_sha256 or ""
    if expected_corpus_manifest_sha256 is not None and manifest != expected_corpus_manifest_sha256:
        raise ValueError("corpus manifest digest differs from the frozen benchmark")
    provisions = read_provisions(corpus)
    unknown = sorted(
        {pid for case in cases for group in evidence_groups(case) for pid in group}
        - provisions.keys()
    )
    if unknown:
        raise ValueError(f"labels name provisions that are not in the corpus: {unknown}")
    warmup_seconds = None if completer is None else _warm_up(completer)

    results = []
    for case in cases:
        benchmark_label = case.get("benchmark")
        input_locale = benchmark_label["input_locale"] if benchmark_label is not None else None
        hits = index.search(case["question"], top_k, input_locale=input_locale)
        retrieved = [hit.provision_version_id for hit in hits]
        groups = evidence_groups(case)
        covered_at = {
            k: bool(groups) and all(set(group).intersection(retrieved[:k]) for group in groups)
            for k in COVERAGE_AT
            if k <= top_k
        }
        analysis = None
        if "analysis" in case:
            labels = case["analysis"]
            predicted = analyze_text(
                case["question"],
                labels.get("history", []),
                {f["field"] for f in labels.get("facts", [])},
            )
            analysis = AnalysisResult(labels["expected"], predicted)
        base = CaseResult(
            id=case["id"],
            expected_outcome=case["expected_outcome"],
            reviewed=case["reviewed_by"] is not None,
            required_provisions=list(case.get("required_provisions", [])),
            retrieved=retrieved,
            covered_at=covered_at,
            analysis=analysis,
            evidence_groups=case.get("evidence_groups"),
            benchmark=benchmark_label,
            answer_locale=case["locale"] if benchmark_label is not None else None,
        )
        if completer is None:
            results.append(base)
            continue
        if not hits:
            results.append(replace(base, outcome="limited", seconds=0.0))
            continue
        request = build_request(
            request_id=f"eval-{case['id']}",
            release_id=f"dev-{manifest}",
            question=case["question"],
            locale=case["locale"],
            domain=case["domain"],
            provisions=provisions,
            hits=hits,
        )
        try:
            generation = generate(request, completer)
        except OSError as error:
            results.append(replace(base, model_called=True, error=str(error)))
            continue
        verification = generation.verification
        results.append(
            replace(
                base,
                model_called=True,
                outcome=verification.outcome,
                claims_kept=len(verification.claims),
                dropped=dict(sorted(verification.dropped.items())),
                risk_flags=list(verification.risk_flags),
                invalid=verification.invalid,
                seconds=generation.seconds,
                first_token_seconds=generation.first_token_seconds,
                prompt_tokens=generation.prompt_tokens,
                completion_tokens=generation.completion_tokens,
            )
        )
    return EvaluationRun(results, manifest, warmup_seconds)


def _warm_up(completer: Completer) -> float:
    started = time.monotonic()
    completer.complete([{"role": "user", "content": "Reply with ok set to true."}], WARM_UP_SCHEMA)
    return round(time.monotonic() - started, 3)
