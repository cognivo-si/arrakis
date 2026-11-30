"""Run labeled cases through retrieval and, optionally, a model plus the citation check."""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from huquqim_ml.evaluation.cases import EvalCase
from huquqim_ml.generate import Completer, build_request, generate, read_provisions
from huquqim_ml.retrieval import DEFAULT_ANALYZER, DEFAULT_TOP_K, Bm25Index

COVERAGE_AT = (1, 5, 8)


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
    error: str | None = None


def evaluate(
    corpus: Path,
    cases: Sequence[EvalCase],
    *,
    top_k: int = DEFAULT_TOP_K,
    analyzer: str = DEFAULT_ANALYZER,
    completer: Completer | None = None,
) -> tuple[list[CaseResult], str]:
    """Score every case; return the results and the corpus manifest SHA-256.

    Without a ``completer`` only retrieval is scored. A case whose question matches
    no provision is ``limited`` without a model call, as in the ``ask`` command.
    """
    index = Bm25Index.from_corpus(corpus, analyzer)
    provisions = read_provisions(corpus)
    unknown = sorted(
        {pid for case in cases for pid in case["required_provisions"]} - provisions.keys()
    )
    if unknown:
        raise ValueError(f"labels name provisions that are not in the corpus: {unknown}")
    manifest = index.corpus_manifest_sha256 or ""

    results = []
    for case in cases:
        hits = index.search(case["question"], top_k)
        retrieved = [hit.provision_version_id for hit in hits]
        required = case["required_provisions"]
        covered_at = {
            k: bool(required) and set(required) <= set(retrieved[:k])
            for k in COVERAGE_AT
            if k <= top_k
        }
        base = CaseResult(
            id=case["id"],
            expected_outcome=case["expected_outcome"],
            reviewed=case["reviewed_by"] is not None,
            required_provisions=list(required),
            retrieved=retrieved,
            covered_at=covered_at,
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
            )
        )
    return results, manifest
