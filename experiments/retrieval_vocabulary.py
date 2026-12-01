"""Compare retrieval variants on the development partition of a frozen benchmark."""

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from experiments.retrieval_dense import e5_rankings, reciprocal_rank_fusion
from huquqim_ml.common.io import sha256_hex
from huquqim_ml.evaluation.benchmark import verify_benchmark
from huquqim_ml.evaluation.cases import EvalCase, evidence_groups, load_cases
from huquqim_ml.retrieval import Bm25Index
from huquqim_ml.retrieval.bm25 import tokenize

DEPTH = 20
TOP_K = 5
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
        "covered_at_5": (
            all(rank is not None and rank <= TOP_K for rank in evidence_ranks)
            if evidence_ranks
            else None
        ),
    }


def run_experiment(
    corpus: Path,
    case_file: Path,
    benchmark: Path,
    synonyms: Path,
    *,
    dense_device: str | None = None,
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
    dense_rankings: list[list[str]] = [[] for _ in development]
    if dense_device is not None:
        dense_rankings, dense = e5_rankings(
            corpus, [case["question"] for case in development], dense_device, DEPTH
        )
    results = []
    for case, dense_ids in zip(development, dense_rankings, strict=True):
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
        results.append(
            {
                "id": case["id"],
                "input_locale": locale,
                "reviewed": case["reviewed_by"] is not None,
                "expansions": added,
                "rankings": rankings,
            }
        )
    return {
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("benchmark", type=Path, help="directory with manifest.json and cases.jsonl")
    parser.add_argument("--synonyms", type=Path, default=SYNONYMS)
    parser.add_argument("--dense-device", choices=("cpu", "cuda", "mps"))
    args = parser.parse_args()
    report = run_experiment(
        args.corpus,
        args.benchmark / "cases.jsonl",
        args.benchmark,
        args.synonyms,
        dense_device=args.dense_device,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
