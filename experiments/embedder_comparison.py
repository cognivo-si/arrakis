"""Compare dense embedders on the 39 development questions, alone and fused with BM25.

Every model ranks the same broad corpus with the same chunking; hybrid rows fuse each
dense ranking with one shared BM25 ranking by reciprocal rank fusion. No journey scope
is applied, so the numbers compare embedders with each other, not with the serving path.
"""

import argparse
import json
import sys
from pathlib import Path

from experiments.retrieval_dense import DENSE_MODELS, rank_dense_batch
from huquqim_ml.evaluation import load_cases
from huquqim_ml.evaluation.cases import evidence_groups
from huquqim_ml.retrieval.bm25 import Bm25Index
from huquqim_ml.retrieval.dense import RRF_DEPTH, reciprocal_rank_fusion

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT.parent / "huquqim-ai-data"
CORPUS = "lexuz/broad/sha256-16157a8bc6678d4af55354bb409efae438af0bda96a2f580ed4aed1f2325885b"
CUTOFFS = (1, 5, 20)
DEFAULT_MODELS = "BAAI/bge-m3,Snowflake/snowflake-arctic-embed-l-v2.0,Metric-AI/UTE-1"


def covered(groups: list[list[str]], ranking: list[str], cutoff: int) -> bool:
    top = set(ranking[:cutoff])
    return bool(groups) and all(top.intersection(group) for group in groups)


def coverage(groups: list[list[list[str]]], rankings: list[list[str]]) -> dict[str, int]:
    return {
        f"top{k}": sum(covered(g, r, k) for g, r in zip(groups, rankings, strict=True))
        for k in CUTOFFS
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--device", default="cpu", help="cpu, mps or cuda")
    parser.add_argument("--models", default=DEFAULT_MODELS, help="comma-separated model ids")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    models = args.models.split(",")
    for name in models:
        if name not in DENSE_MODELS:
            parser.error(f"unknown model {name}; choose from {', '.join(DENSE_MODELS)}")
    data = args.data_root.resolve()
    corpus = data / CORPUS
    cases, _ = load_cases(data / "evaluation/general-domains-v1.jsonl")
    if len(cases) != 39:
        parser.error(f"expected 39 development questions, found {len(cases)}")
    answerable = [case for case in cases if case["expected_outcome"] == "answer"]
    questions = [case["question"] for case in answerable]
    groups = [evidence_groups(case) for case in answerable]

    bm25 = Bm25Index.from_corpus(corpus)
    lexical = [
        [hit.provision_version_id for hit in bm25.search(q, RRF_DEPTH, round_scores=False)]
        for q in questions
    ]
    rows = {"bm25": coverage(groups, lexical)}
    for name in models:
        batch = rank_dense_batch(
            corpus, questions, args.device, RRF_DEPTH, model_name=name, batch_size=args.batch_size
        )
        rows[f"dense {name}"] = coverage(groups, batch.full_corpus)
        pairs = zip(lexical, batch.full_corpus, strict=True)
        fused = [reciprocal_rank_fusion(lx, dn) for lx, dn in pairs]
        rows[f"hybrid {name}"] = coverage(groups, fused)

    print(f"{'setup':55} top1 top5 top20  (of {len(answerable)})", file=sys.stderr)
    for setup, row in rows.items():
        print(f"{setup:55} {row['top1']:4} {row['top5']:4} {row['top20']:5}", file=sys.stderr)
    print(json.dumps({"questions": len(answerable), "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
