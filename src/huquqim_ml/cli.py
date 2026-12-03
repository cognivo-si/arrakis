"""Command line: capture, rebuild, verify, search, analyze, ask and evaluate prepared corpora.

python -m huquqim_ml.cli prepare --source PARQUET_ROOT --raw-root RAW_DIR [--corpus NAME] OUTPUT
python -m huquqim_ml.cli rebuild CORPUS OUTPUT
python -m huquqim_ml.cli verify CORPUS
python -m huquqim_ml.cli search CORPUS QUESTION [--top-k N]
python -m huquqim_ml.cli analyze CORPUS REQUEST.json [--analyzer NAME]
python -m huquqim_ml.cli ask CORPUS QUESTION [--base-url URL] [--model NAME]
python -m huquqim_ml.cli freeze-benchmark CORPUS CASES OUTPUT
python -m huquqim_ml.cli evaluate CORPUS CASES OUTPUT [--retrieval-only]
python -m huquqim_ml.cli evaluate-dialogues CORPUS DIALOGUES OUTPUT [--max-questions N]
"""

import argparse
import json
import platform
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

from huquqim_ml.analyze import analyze
from huquqim_ml.corpus import (
    CORPUS_SPECS,
    capture_snapshot,
    prepare_corpus,
    read_snapshot,
    verify_corpus,
)
from huquqim_ml.evaluation import evaluate, load_cases, source_revision, write_report
from huquqim_ml.evaluation.benchmark import freeze_benchmark, verify_benchmark
from huquqim_ml.evaluation.dialogue import load_dialogues, run_dialogues, write_dialogue_report
from huquqim_ml.evaluation.run import JOURNEY_SCOPE_MODES
from huquqim_ml.generate import (
    DEFAULT_SERVER,
    INTERVIEW_PROMPT_VERSION,
    PROMPT_VERSION,
    SERVER_PRESETS,
    ChatClient,
    build_request,
    generate,
    read_provisions,
)
from huquqim_ml.retrieval import ANALYZERS, DEFAULT_ANALYZER, DEFAULT_TOP_K, Bm25Index
from huquqim_ml.retrieval.bm25 import BM25_VERSION, runtime_retrieval_revision
from huquqim_ml.retrieval.dense import (
    BGE_MODEL,
    BGE_SPEC,
    RETRIEVERS,
    BgeEncoder,
    build_corpus_vectors,
    retrieval_revision,
)
from huquqim_ml.retrieval.release import build_indexes, load_index


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="huquqim_ml.cli", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="capture a corpus spec and build it")
    prepare.add_argument("--source", type=Path, required=True, help="root of the Parquet export")
    prepare.add_argument(
        "--raw-root", type=Path, required=True, help="crawler raw folder (<nnn>/<id>.html.gz)"
    )
    prepare.add_argument("--corpus", choices=sorted(CORPUS_SPECS), default="wages")
    prepare.add_argument("output", type=Path, help="new corpus directory")

    rebuild = commands.add_parser("rebuild", help="rebuild a corpus from its own snapshot")
    rebuild.add_argument("corpus", type=Path)
    rebuild.add_argument("output", type=Path, help="new corpus directory")

    verify = commands.add_parser("verify", help="check a corpus against its manifest")
    verify.add_argument("corpus", type=Path)

    search = commands.add_parser("search", help="rank a corpus's provisions with BM25")
    search.add_argument("corpus", type=Path)
    search.add_argument("question")
    search.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    search.add_argument("--analyzer", choices=ANALYZERS, default=DEFAULT_ANALYZER)
    search.add_argument("--journey", help="wages or purchase to limit candidates by act")

    build = commands.add_parser("build-index", help="build both indexes from an evidence release")
    build.add_argument("release", type=Path)
    build.add_argument("output", type=Path)
    build.add_argument("--analyzer", choices=ANALYZERS, default=DEFAULT_ANALYZER)
    build.add_argument("--dense", type=Path, metavar="MODEL_DIR")
    build.add_argument("--dense-device", default="cpu")

    vectors = commands.add_parser("build-vectors", help="build BGE-M3 vectors for a corpus")
    vectors.add_argument("corpus", type=Path)
    vectors.add_argument("output", type=Path)
    vectors.add_argument("--dense", type=Path, metavar="MODEL_DIR", required=True)
    vectors.add_argument("--dense-device", default="cpu")

    lookup = commands.add_parser("search-index", help="query a packaged release index")
    lookup.add_argument("directory", type=Path)
    lookup.add_argument("release_id")
    lookup.add_argument("scope", choices=("reviewed", "related"))
    lookup.add_argument("question")
    lookup.add_argument("--journey", help="wages or purchase to limit candidates by act")
    lookup.add_argument("--top-k", type=int, default=10)
    lookup.add_argument("--manifest-sha256", help="expected SHA-256 of the index manifest")

    analysis = commands.add_parser("analyze", help="retrieve candidates for an AnalyzeRequest")
    analysis.add_argument("corpus", type=Path)
    analysis.add_argument("request", type=Path, help="AnalyzeRequest JSON file")
    analysis.add_argument("--analyzer", choices=ANALYZERS, default=DEFAULT_ANALYZER)

    ask = commands.add_parser("ask", help="retrieve, ask a local model, verify its citations")
    ask.add_argument("corpus", type=Path)
    ask.add_argument("question")
    ask.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    ask.add_argument("--analyzer", choices=ANALYZERS, default=DEFAULT_ANALYZER)
    ask.add_argument("--base-url", default="http://localhost:1234/v1")
    ask.add_argument("--model", default="qwen/qwen3.5-9b")
    ask.add_argument("--server", choices=sorted(SERVER_PRESETS), default=DEFAULT_SERVER)
    ask.add_argument("--timeout", type=float, default=60.0)
    ask.add_argument("--domain", default="wages")
    ask.add_argument("--locale", default="uz_latn", choices=["uz_latn", "uz_cyrl", "ru"])

    evaluation = commands.add_parser("evaluate", help="score labeled cases; write a report")
    evaluation.add_argument("corpus", type=Path)
    evaluation.add_argument("cases", type=Path, help="JSON Lines of labeled cases")
    evaluation.add_argument("output", type=Path, help="new report directory")
    evaluation.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    evaluation.add_argument("--analyzer", choices=ANALYZERS, default=DEFAULT_ANALYZER)
    evaluation.add_argument("--retrieval-only", action="store_true", help="skip the model")
    evaluation.add_argument("--retriever", choices=RETRIEVERS, default="bm25")
    evaluation.add_argument(
        "--vectors", type=Path, help="corpus vector directory from build-vectors"
    )
    evaluation.add_argument("--dense-model-dir", type=Path)
    evaluation.add_argument("--dense-device", default="cpu")
    evaluation.add_argument(
        "--journey-scope",
        choices=JOURNEY_SCOPE_MODES,
        default="none",
        help="retrieve globally, by the Analyze prediction, or by the gold benchmark label",
    )
    evaluation.add_argument("--base-url", default="http://localhost:1234/v1")
    evaluation.add_argument("--model", default="qwen/qwen3.5-9b")
    evaluation.add_argument("--server", choices=sorted(SERVER_PRESETS), default=DEFAULT_SERVER)
    evaluation.add_argument("--timeout", type=float, default=180.0)
    evaluation.add_argument("--benchmark", type=Path, help="frozen benchmark directory")
    evaluation.add_argument("--split", choices=("dev", "test"))
    evaluation.add_argument("--hardware", help="serving hardware description for benchmark lineage")

    dialogues = commands.add_parser(
        "evaluate-dialogues", help="play scripted interview dialogues against a model"
    )
    dialogues.add_argument("corpus", type=Path)
    dialogues.add_argument("dialogues", type=Path, help="JSON Lines of scripted dialogues")
    dialogues.add_argument("output", type=Path, help="new report directory")
    dialogues.add_argument("--max-questions", type=int, default=3)
    dialogues.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    dialogues.add_argument("--analyzer", choices=ANALYZERS, default=DEFAULT_ANALYZER)
    dialogues.add_argument("--retriever", choices=RETRIEVERS, default="bm25")
    dialogues.add_argument("--vectors", type=Path, help="corpus vector directory")
    dialogues.add_argument("--dense-model-dir", type=Path)
    dialogues.add_argument("--dense-device", default="cpu")
    dialogues.add_argument("--base-url", default="http://localhost:1234/v1")
    dialogues.add_argument("--model", default="qwen/qwen3.5-9b")
    dialogues.add_argument("--server", choices=sorted(SERVER_PRESETS), default=DEFAULT_SERVER)
    dialogues.add_argument("--timeout", type=float, default=180.0)
    dialogues.add_argument("--hardware", help="serving hardware description for lineage")

    freeze = commands.add_parser("freeze-benchmark", help="pin case and corpus digests")
    freeze.add_argument("corpus", type=Path)
    freeze.add_argument("cases", type=Path)
    freeze.add_argument("output", type=Path, help="new benchmark directory")

    args = parser.parse_args(argv)
    result: Any
    try:
        if args.command == "prepare":
            snapshot = capture_snapshot(args.source, args.raw_root, CORPUS_SPECS[args.corpus])
            result = prepare_corpus(snapshot, args.output)
        elif args.command == "rebuild":
            result = prepare_corpus(read_snapshot(args.corpus), args.output)
        elif args.command == "verify":
            result = verify_corpus(args.corpus)
        elif args.command == "build-index":
            encoder = BgeEncoder(args.dense, args.dense_device) if args.dense is not None else None
            result = build_indexes(args.release, args.output, args.analyzer, dense_encoder=encoder)
        elif args.command == "build-vectors":
            result = build_corpus_vectors(
                args.corpus, args.output, BgeEncoder(args.dense, args.dense_device)
            )
        elif args.command == "search-index":
            packaged = load_index(
                args.directory,
                args.release_id,
                args.scope,
                expected_manifest_sha256=args.manifest_sha256,
            )
            result = {
                "release_id": packaged.release_id,
                "retrieval_revision": packaged.revision,
                "hits": [
                    asdict(hit)
                    for hit in packaged.search(args.question, args.top_k, journey=args.journey)
                ],
            }
        elif args.command == "analyze":
            request = json.loads(args.request.read_bytes())
            result = analyze(Bm25Index.from_corpus(args.corpus, args.analyzer), request)
        elif args.command == "ask":
            result = _ask(args)
        elif args.command == "evaluate":
            result = _evaluate(args)
        elif args.command == "evaluate-dialogues":
            result = _evaluate_dialogues(args)
        elif args.command == "freeze-benchmark":
            result = freeze_benchmark(args.corpus, args.cases, args.output)
        else:
            index = Bm25Index.from_corpus(args.corpus, args.analyzer)
            result = {
                "corpus_manifest_sha256": index.corpus_manifest_sha256,
                "hits": [
                    asdict(hit)
                    for hit in index.search(args.question, args.top_k, journey=args.journey)
                ],
            }
    except (OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def _ask(args: argparse.Namespace) -> dict[str, Any]:
    index = Bm25Index.from_corpus(args.corpus, args.analyzer)
    hits = index.search(args.question, args.top_k)
    if not hits:
        return {"outcome": "limited", "reason": "no matching provisions", "hits": []}
    request = build_request(
        request_id=f"cli-{uuid.uuid4()}",
        release_id=f"dev-{index.corpus_manifest_sha256}",
        question=args.question,
        locale=args.locale,
        domain=args.domain,
        provisions=read_provisions(args.corpus),
        hits=hits,
    )
    client = ChatClient(args.base_url, args.model, args.timeout, server=args.server)
    result = generate(request, client)
    verification = result.verification
    return {
        "outcome": verification.outcome,
        "claims": [asdict(claim) for claim in verification.claims],
        "dropped": dict(sorted(verification.dropped.items())),
        "risk_flags": list(verification.risk_flags),
        "follow_up_question": verification.follow_up_question,
        "abstained": verification.abstained,
        "invalid": verification.invalid,
        "passages": [p["locator"] for p in request["passages"]],
        "model_revision": result.model_revision,
        "prompt_version": result.prompt_version,
        "seconds": result.seconds,
        "corpus_manifest_sha256": index.corpus_manifest_sha256,
    }


def _evaluate_dialogues(args: argparse.Namespace) -> dict[str, Any]:
    dialogues, dialogues_sha256 = load_dialogues(args.dialogues)
    client = ChatClient(args.base_url, args.model, args.timeout, server=args.server)
    run = run_dialogues(
        args.corpus,
        dialogues,
        client,
        max_questions=args.max_questions,
        top_k=args.top_k,
        analyzer=args.analyzer,
        retriever=args.retriever,
        vectors=args.vectors,
        model_dir=args.dense_model_dir,
        dense_device=args.dense_device,
    )
    retrieval: dict[str, Any] = {
        "method": args.retriever,
        "analyzer": args.analyzer,
        "top_k": args.top_k,
    }
    if args.retriever != "bm25":
        retrieval.update(
            model=BGE_MODEL,
            model_revision=BGE_SPEC.revision,
            device=args.dense_device,
            vector_manifest_sha256=run.vector_manifest_sha256,
        )
    lineage = {
        "source": source_revision(Path(__file__).resolve().parent),
        "corpus_manifest_sha256": run.corpus_manifest_sha256,
        "dialogues_file": args.dialogues.name,
        "dialogues_sha256": dialogues_sha256,
        "retrieval": retrieval,
        "model": client.model,
        "server": client.server,
        "prompt_version": INTERVIEW_PROMPT_VERSION,
        "evaluator_platform": platform.platform(),
        "serving_hardware": args.hardware,
    }
    return write_dialogue_report(args.output, run, lineage)


def _evaluate(args: argparse.Namespace) -> dict[str, Any]:
    cases, cases_sha256 = load_cases(args.cases)
    if (args.benchmark is None) != (args.split is None):
        raise ValueError("--benchmark and --split must be specified together")
    if args.benchmark is None and any("benchmark" in case for case in cases):
        raise ValueError("benchmark cases require --benchmark and --split")
    pinned_corpus = None
    revision = retrieval_revision(
        args.retriever, runtime_retrieval_revision(f"bm25-v{BM25_VERSION}-{args.analyzer}")
    )
    benchmark_lineage = None
    if args.benchmark is not None:
        pinned_corpus, benchmark_digest = verify_benchmark(args.benchmark, cases, cases_sha256)
        cases = [case for case in cases if case["benchmark"]["split"] == args.split]
        benchmark_lineage = {
            "manifest_sha256": benchmark_digest,
            "split": args.split,
            "retrieval_revision": revision,
            "evaluator_platform": platform.platform(),
            "serving_hardware": args.hardware,
        }
    client = (
        None
        if args.retrieval_only
        else ChatClient(args.base_url, args.model, args.timeout, server=args.server)
    )
    run = evaluate(
        args.corpus,
        cases,
        top_k=args.top_k,
        analyzer=args.analyzer,
        completer=client,
        expected_corpus_manifest_sha256=pinned_corpus,
        journey_scope=args.journey_scope,
        retriever=args.retriever,
        vectors=args.vectors,
        model_dir=args.dense_model_dir,
        dense_device=args.dense_device,
    )
    retrieval = {"method": args.retriever, "analyzer": args.analyzer, "top_k": args.top_k}
    if args.retriever != "bm25":
        retrieval.update(
            model=BGE_MODEL,
            model_revision=BGE_SPEC.revision,
            retrieval_revision=revision,
            device=args.dense_device,
            vector_manifest_sha256=run.vector_manifest_sha256,
        )
    lineage = {
        "source": source_revision(Path(__file__).resolve().parent),
        "corpus_manifest_sha256": run.corpus_manifest_sha256,
        "cases_file": args.cases.name,
        "cases_sha256": cases_sha256,
        "retrieval": retrieval,
        "model": None if client is None else client.model,
        "server": None if client is None else client.server,
        "prompt_version": None if client is None else PROMPT_VERSION,
    }
    if benchmark_lineage is not None:
        lineage["benchmark"] = benchmark_lineage
    report: dict[str, Any] = write_report(args.output, run, lineage, benchmark_split=args.split)
    return report


if __name__ == "__main__":
    main()
