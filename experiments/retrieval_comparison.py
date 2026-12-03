"""Run the three development retrieval baselines against the serving-shaped index."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from tempfile import mkdtemp

from huquqim_ml.common.git import source_revision
from huquqim_ml.evaluation import evaluate, load_cases
from huquqim_ml.retrieval.rerank import RERANK_WEIGHTS_SHA256, CrossEncoderReranker

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT.parent / "huquqim-ai-data"
CORPUS = "lexuz/broad/sha256-16157a8bc6678d4af55354bb409efae438af0bda96a2f580ed4aed1f2325885b"
ENCODER = "models/bge-m3/5617a9f61b028005a4858fdac845db406aefb181"
RERANKER = "models/bge-reranker-v2-m3/953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    data = args.data_root.resolve()
    corpus = data / CORPUS
    vectors = data / "vectors/broad-release-index-v1"
    encoder = data / ENCODER
    reranker = data / RERANKER
    cases_path = data / "evaluation/general-domains-v1.jsonl"
    for path in (corpus, vectors, encoder, reranker, cases_path):
        if not path.exists():
            parser.error(f"required input does not exist: {path}")

    cases, cases_digest = load_cases(cases_path)
    if len(cases) != 39:
        parser.error(f"expected 39 development questions, found {len(cases)}")
    output = Path(mkdtemp(prefix="retrieval-parity-", dir=data))
    print(f"Results directory: {output}", flush=True)
    for name in ("bm25", "hybrid", "hybrid-rerank30"):
        print(f"Running {name}...", flush=True)
        rerank = name == "hybrid-rerank30"
        run = evaluate(
            corpus,
            cases,
            top_k=20,
            journey_scope="predicted",
            retriever="bm25" if name == "bm25" else "hybrid",
            vectors=vectors,
            model_dir=encoder,
            dense_device=args.device,
            reranker=CrossEncoderReranker(reranker, args.device) if rerank else None,
            rerank_depth=30,
            oracle_locale=False,
            query_expansion=False,
        )
        rows = [row for row in run.results if row.evidence_groups or row.required_provisions]
        if len(rows) != len(cases):
            raise ValueError(f"{name} has {len(rows)} answerable cases; expected {len(cases)}")
        groups = defaultdict(list)
        for row in rows:
            groups["all"].append(row)
            if row.benchmark:
                groups[f"locale.{row.benchmark['input_locale']}"].append(row)
                groups[f"family.{row.benchmark['family_id']}"].append(row)
        result = {
            "setup": name,
            "split": "dev",
            "labels": "unreviewed",
            "cases_sha256": cases_digest,
            "source": source_revision(ROOT),
            "corpus_sha256": run.corpus_manifest_sha256,
            "vector_manifest_sha256": run.vector_manifest_sha256,
            "reranker_weights_sha256": RERANK_WEIGHTS_SHA256 if rerank else None,
            "retrieval_revision": run.retrieval_revision,
            "journey_scope": run.journey_scope,
            "input_locale_mode": "detected",
            "query_expansion": False,
            "coverage": {
                group: {
                    "cases": len(members),
                    **{f"top_{k}": sum(row.covered_at[k] for row in members) for k in (1, 5, 20)},
                }
                for group, members in sorted(groups.items())
            },
        }
        with (output / f"{name}.json").open("x", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
