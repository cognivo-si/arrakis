"""Compare retrieval variants on the development partition of a frozen benchmark."""

import argparse
import json
import sys
from collections.abc import Mapping
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

from experiments.retrieval_dense import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_DTYPE,
    DEFAULT_MODEL,
    DENSE_MODELS,
    DTYPES,
    dense_rankings,
    rank_dense_batch,
    reciprocal_rank_fusion,
)
from huquqim_ml.common.io import sha256_hex
from huquqim_ml.evaluation.benchmark import verify_benchmark
from huquqim_ml.evaluation.cases import EvalCase, evidence_groups, load_cases
from huquqim_ml.retrieval import Bm25Index
from huquqim_ml.retrieval.bm25 import tokenize

DEPTH = 20
TOP_K = 5
ORACLE_CUTOFFS = (1, TOP_K, DEPTH)
SYNONYMS = Path(__file__).with_name("retrieval_synonyms.json")


def expand_query(question: str, input_locale: str, rules: Mapping[str, str]) -> list[str]:
    """Find original input phrases once and return unique terms to append."""
    if input_locale not in {"uz_latn", "uz_cyrl"}:
        return []
    tokens = tokenize(question, transliterate=input_locale == "uz_cyrl")
    expansions = []
    for phrase, replacement in rules.items():
        words = tokenize(phrase)
        if words and any(
            tokens[start : start + len(words)] == words for start in range(len(tokens))
        ):
            expansions.append(replacement)
    return list(dict.fromkeys(expansions))


def _covered_at(evidence_ranks: list[int | None], cutoff: int) -> bool | None:
    if not evidence_ranks:
        return None
    return all(rank is not None and rank <= cutoff for rank in evidence_ranks)


def _score(case: EvalCase, ranked: list[str]) -> dict[str, Any]:
    evidence_ranks = [
        next(
            (rank for rank, provision in enumerate(ranked[:DEPTH], start=1) if provision in group),
            None,
        )
        for group in evidence_groups(case)
    ]
    return {
        "retrieved": ranked[:TOP_K],
        "evidence_group_ranks": evidence_ranks,
        "covered_at_5": _covered_at(evidence_ranks, TOP_K),
    }


def _oracle_summary(cases: list[dict[str, Any]], methods: tuple[str, ...]) -> dict[str, Any]:
    answerable = [case for case in cases if case["rankings"]["bm25"]["evidence_group_ranks"]]
    scores = {}
    for method in methods:
        full, scoped, regressions = {}, {}, {}
        for k in ORACLE_CUTOFFS:
            before = [
                _covered_at(case["rankings"][method]["evidence_group_ranks"], k)
                for case in answerable
            ]
            after = [
                _covered_at(case["rankings"][f"{method}_oracle_journey"]["evidence_group_ranks"], k)
                for case in answerable
            ]
            metric = f"top{k}"
            full[metric] = sum(hit is True for hit in before)
            scoped[metric] = sum(hit is True for hit in after)
            regressions[metric] = [
                case["id"]
                for case, was_covered, is_covered in zip(answerable, before, after, strict=True)
                if was_covered and not is_covered
            ]
        scores[method] = {"full_corpus": full, "scoped": scoped, "regressions": regressions}
    return {
        "cases": len(cases),
        "answerable": len(answerable),
        "reviewed_cases": sum(case["reviewed"] for case in cases),
        "methods": scores,
    }


def run_experiment(
    corpus: Path,
    case_file: Path,
    benchmark: Path,
    synonyms: Path,
    *,
    dense_device: str | None = None,
    dense_model: str = DEFAULT_MODEL,
    batch_size: int = DEFAULT_BATCH_SIZE,
    dtype: str = DEFAULT_DTYPE,
    vectors_dir: Path | None = None,
    oracle_journey: bool = False,
) -> dict[str, Any]:
    cases, cases_digest = load_cases(case_file)
    corpus_digest, benchmark_digest = verify_benchmark(benchmark, cases, cases_digest)
    index = Bm25Index.from_corpus(corpus, "exact")
    if index.corpus_manifest_sha256 != corpus_digest:
        raise ValueError("corpus manifest digest differs from the frozen benchmark")
    synonym_bytes = synonyms.read_bytes()
    rules = json.loads(synonym_bytes)
    development = [case for case in cases if case.get("benchmark", {}).get("split") == "dev"]
    dense: dict[str, Any] | None = None
    dense_ids_by_case: list[list[str]] = [[] for _ in development]
    scoped_dense_by_case: list[list[str] | None] = [None] * len(development)
    if dense_device is not None:
        questions = [case["question"] for case in development]
        options: dict[str, Any] = {
            "model_name": dense_model,
            "batch_size": batch_size,
            "dtype": dtype,
            "vectors_dir": vectors_dir,
        }
        # Third-party model setup and progress must stay out of the JSON output.
        with redirect_stdout(sys.stderr):
            if oracle_journey:
                batch = rank_dense_batch(
                    corpus,
                    questions,
                    dense_device,
                    DEPTH,
                    journeys=[case["benchmark"]["journey"] for case in development],
                    **options,
                )
                assert batch.scoped is not None
                dense_ids_by_case, dense = batch.full_corpus, batch.metadata
                scoped_dense_by_case = list(batch.scoped)
            else:
                dense_ids_by_case, dense = dense_rankings(
                    corpus, questions, dense_device, DEPTH, **options
                )
    results: list[dict[str, Any]] = []
    for case, dense_ids, scoped_dense in zip(
        development, dense_ids_by_case, scoped_dense_by_case, strict=True
    ):
        question, locale = case["question"], case["benchmark"]["input_locale"]
        added = expand_query(question, locale, rules["uzbek"])
        baseline = [
            hit.provision_version_id for hit in index.search(question, DEPTH, input_locale=locale)
        ]
        expanded = baseline
        if added:
            expanded = [
                hit.provision_version_id
                for hit in index.search(" ".join([question, *added]), DEPTH, input_locale=locale)
            ]
        rankings = {"bm25": _score(case, baseline), "synonym_bm25": _score(case, expanded)}
        if dense is not None:
            rankings["dense"] = _score(case, dense_ids)
            rankings["hybrid"] = _score(case, reciprocal_rank_fusion(baseline, dense_ids))
        result = {
            "id": case["id"],
            "input_locale": locale,
            "reviewed": case["reviewed_by"] is not None,
            "expansions": added,
            "rankings": rankings,
        }
        if oracle_journey:
            journey = case["benchmark"]["journey"]
            result["oracle_journey"] = journey
            scoped = [
                hit.provision_version_id
                for hit in index.search(question, DEPTH, input_locale=locale, journey=journey)
            ]
            rankings["bm25_oracle_journey"] = _score(case, scoped)
            if scoped_dense is not None:
                rankings["dense_oracle_journey"] = _score(case, scoped_dense)
        results.append(result)
    report: dict[str, Any] = {
        "split": "dev",
        "benchmark_sha256": benchmark_digest,
        "corpus_manifest_sha256": corpus_digest,
        "bm25_revision": index.revision,
        "candidate_depth": DEPTH,
        "synonyms_sha256": sha256_hex(synonym_bytes),
        "synonyms_reviewed_by": rules["reviewed_by"],
        "dense": dense,
        "cases": results,
    }
    if oracle_journey:
        methods = ("bm25", "dense") if dense is not None else ("bm25",)
        by_journey: dict[str, list[dict[str, Any]]] = {}
        for case_result in results:
            by_journey.setdefault(case_result["oracle_journey"], []).append(case_result)
        report["oracle_journey"] = {
            "routing": "oracle journey",
            "journey_source": "benchmark.journey",
            "overall": _oracle_summary(results, methods),
            "by_journey": {
                journey: _oracle_summary(group, methods) for journey, group in by_journey.items()
            },
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("benchmark", type=Path, help="directory with manifest.json and cases.jsonl")
    parser.add_argument("--synonyms", type=Path, default=SYNONYMS)
    parser.add_argument(
        "--oracle-journey",
        action="store_true",
        help="compare full-corpus and scoped rankings using the gold journey",
    )
    parser.add_argument("--dense-device", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--dense-model", choices=tuple(DENSE_MODELS), default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--dtype", choices=DTYPES, default=DEFAULT_DTYPE)
    parser.add_argument(
        "--save-vectors",
        type=Path,
        metavar="DIR",
        help="write-once directory for the encoded passage vectors",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.save_vectors is not None and args.dense_device is None:
        parser.error("--save-vectors requires --dense-device")
    report = run_experiment(
        args.corpus,
        args.benchmark / "cases.jsonl",
        args.benchmark,
        args.synonyms,
        dense_device=args.dense_device,
        dense_model=args.dense_model,
        batch_size=args.batch_size,
        dtype=args.dtype,
        vectors_dir=args.save_vectors,
        oracle_journey=args.oracle_journey,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
