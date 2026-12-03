"""Run labeled cases through retrieval and, optionally, a model plus the citation check."""

import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from huquqim_ml.analyze.service import analyze_text
from huquqim_ml.analyze.turns import retrieval_journey
from huquqim_ml.evaluation.analysis import AnalysisResult
from huquqim_ml.evaluation.cases import BenchmarkLabel, EvalCase, evidence_groups
from huquqim_ml.generate import Completer, build_request, generate, read_provisions
from huquqim_ml.retrieval import DEFAULT_ANALYZER, DEFAULT_TOP_K, Bm25Index
from huquqim_ml.retrieval.dense import (
    RETRIEVERS,
    BgeEncoder,
    DenseIndex,
    load_corpus_vectors,
    search_ranked,
)
from huquqim_ml.retrieval.glossary import expand_query
from huquqim_ml.retrieval.rerank import RERANK_DEPTH, Reranker, rerank
from huquqim_ml.retrieval.scopes import JourneyScopeUnavailable, supported_journey

JOURNEY_COVERAGE_AT = (1, 5, 20)
COVERAGE_AT = (1, 3, 5, 8)
JOURNEY_SCOPE_MODES = ("none", "predicted", "oracle")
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
    predicted_journey: str | None = None
    applied_journey: str | None = None
    retrieval_seconds: float | None = None


@dataclass(frozen=True)
class EvaluationRun:
    results: list[CaseResult]
    corpus_manifest_sha256: str
    warmup_seconds: float | None = None
    journey_scope: str = "none"
    coverage_depth: int | None = None
    vector_manifest_sha256: str | None = None


def evaluate(
    corpus: Path,
    cases: Sequence[EvalCase],
    *,
    top_k: int = DEFAULT_TOP_K,
    analyzer: str = DEFAULT_ANALYZER,
    completer: Completer | None = None,
    expected_corpus_manifest_sha256: str | None = None,
    journey_scope: str = "none",
    retriever: str = "bm25",
    vectors: Path | None = None,
    model_dir: Path | None = None,
    dense_device: str = "cpu",
    dense_weights_sha256: str | None = None,
    reranker: Reranker | None = None,
    rerank_depth: int = RERANK_DEPTH,
    query_expansion: bool = False,
) -> EvaluationRun:
    """Score every case against the corpus.

    Without a ``completer``, score retrieval and any labeled Analyze outputs.
    With a model, a case with no matching provision is ``limited`` without calling it.
    One untimed warm-up call comes first, so a cold model does not inflate the
    first case; its duration is reported separately.
    """
    if journey_scope not in JOURNEY_SCOPE_MODES:
        raise ValueError(f"unsupported journey scope: {journey_scope!r}")
    if retriever not in RETRIEVERS:
        raise ValueError(f"unsupported retriever: {retriever}")
    if retriever != "bm25" and (vectors is None or model_dir is None):
        raise ValueError(f"{retriever} retrieval requires --vectors and --dense-model-dir")
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    if journey_scope == "oracle":
        missing = next((case["id"] for case in cases if "benchmark" not in case), None)
        if missing is not None:
            raise ValueError(
                f"oracle journey scope requires a benchmark label for case {missing!r}"
            )
    # Score at 20 while keeping the caller's candidate limit for the Generate handoff.
    cutoffs = sorted({k for k in COVERAGE_AT if k <= top_k}.union(JOURNEY_COVERAGE_AT))
    coverage_depth = max(top_k, cutoffs[-1])
    # A reranker reorders a deeper pool; coverage is scored on the reordered list.
    search_depth = max(coverage_depth, rerank_depth) if reranker is not None else coverage_depth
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
    dense = None
    vector_manifest_sha256 = None
    if retriever != "bm25" and vectors is not None and model_dir is not None:
        # A fine-tuned checkpoint is named by its weight digest; vectors must match it.
        passages, vector_manifest_sha256 = load_corpus_vectors(
            corpus, vectors, provisions, weights_sha256=dense_weights_sha256
        )
        locators = {pid: row["article_locator"] for pid, row in provisions.items()}
        encoder = BgeEncoder(model_dir, dense_device, weights_sha256=dense_weights_sha256)
        dense = DenseIndex(passages, locators, encoder)
    warmup_seconds = None if completer is None else _warm_up(completer)

    results = []
    for case in cases:
        benchmark_label = case.get("benchmark")
        input_locale = benchmark_label["input_locale"] if benchmark_label is not None else None
        labels = case.get("analysis")
        predicted_route = None
        predicted = None
        if benchmark_label is not None or journey_scope == "predicted":
            predicted_route = retrieval_journey(case["question"], case["locale"])
            predicted = predicted_route or "other"
        applied: str | None = None
        if journey_scope == "predicted":
            applied = predicted_route
        elif journey_scope == "oracle" and benchmark_label is not None:
            applied = supported_journey(benchmark_label["journey"])
        started = time.perf_counter()
        try:
            ranked = search_ranked(
                index,
                dense,
                retriever,
                expand_query(case["question"]) if query_expansion else case["question"],
                search_depth,
                input_locale=input_locale,
                journey=applied,
                round_scores=True,
            )
        except JourneyScopeUnavailable:
            if journey_scope != "predicted":
                raise
            ranked = []
        if reranker is not None and ranked:
            ranked = rerank(ranked, case["question"], provisions, reranker)
        retrieval_seconds = time.perf_counter() - started
        hits = ranked[:top_k]
        retrieved = [hit.provision_version_id for hit in hits]
        ranked_ids = [hit.provision_version_id for hit in ranked]
        groups = evidence_groups(case)
        covered_at = {
            k: bool(groups) and all(set(group).intersection(ranked_ids[:k]) for group in groups)
            for k in cutoffs
        }
        analysis = None
        if labels is not None:
            prediction = analyze_text(
                case["question"],
                labels.get("history", []),
                {fact["field"] for fact in labels.get("facts", [])},
            )
            analysis = AnalysisResult(labels["expected"], prediction)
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
            predicted_journey=predicted,
            applied_journey=applied,
            retrieval_seconds=retrieval_seconds,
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
            excerpt_focus=case["question"],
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
    return EvaluationRun(
        results,
        manifest,
        warmup_seconds,
        journey_scope=journey_scope,
        coverage_depth=coverage_depth,
        vector_manifest_sha256=vector_manifest_sha256,
    )


def _warm_up(completer: Completer) -> float:
    started = time.monotonic()
    completer.complete([{"role": "user", "content": "Reply with ok set to true."}], WARM_UP_SCHEMA)
    return round(time.monotonic() - started, 3)
