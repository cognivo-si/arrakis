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
python -m huquqim_ml.cli compare-mlflow-runs RUN_ID RUN_ID [--prefix coverage_at_]
python -m huquqim_ml.cli compare-to-baseline --candidate ID --baseline ID --metrics NAMES

evaluate and evaluate-dialogues log to MLflow only with --mlflow (default experiment per
command, see huquqim_ml.tracking.EXPERIMENTS) or --mlflow-experiment NAME.
"""

import argparse
import json
import platform
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

from huquqim_ml.analyze import analyze
from huquqim_ml.analyze.turns import retrieval_journey
from huquqim_ml.common.io import check_new_output
from huquqim_ml.corpus import (
    CORPUS_SPECS,
    capture_snapshot,
    prepare_corpus,
    read_snapshot,
    verify_corpus,
)
from huquqim_ml.corpus.release import RELEASE_INDEX_SHAPE
from huquqim_ml.evaluation import evaluate, load_cases, source_revision, write_report
from huquqim_ml.evaluation.baseline import (
    COMPARISON_ITEMS_ARTIFACT,
    COMPARISON_ITEMS_SCHEMA_VERSION,
    case_comparison_items,
    dialogue_comparison_items,
)
from huquqim_ml.evaluation.benchmark import freeze_benchmark, verify_benchmark
from huquqim_ml.evaluation.dialogue import (
    DIALOGUE_REPORT_SCHEMA_VERSION,
    DialogueRun,
    load_dialogues,
    load_procedure_cards,
    run_dialogues,
    write_dialogue_report,
)
from huquqim_ml.evaluation.report import REPORT_SCHEMA_VERSION
from huquqim_ml.evaluation.run import JOURNEY_SCOPE_MODES, EvaluationRun
from huquqim_ml.generate import (
    DEFAULT_SERVER,
    INTERVIEW_PROMPT_VERSION,
    PLAN_PROMPT_VERSION,
    PROMPT_VERSION,
    SERVER_PRESETS,
    ChatClient,
    build_request,
    generate,
)
from huquqim_ml.generate.client import llm_metadata
from huquqim_ml.generate.verify import VERIFIER_VERSION
from huquqim_ml.retrieval import ANALYZERS, DEFAULT_ANALYZER, DEFAULT_TOP_K, Bm25Index
from huquqim_ml.retrieval.dense import (
    BGE_MODEL,
    BGE_SPEC,
    RETRIEVERS,
    BgeEncoder,
    build_corpus_vectors,
)
from huquqim_ml.retrieval.glossary import GLOSSARY_VERSION
from huquqim_ml.retrieval.release import build_indexes, load_corpus_retrieval, load_index
from huquqim_ml.retrieval.rerank import (
    RERANK_DEPTH,
    RERANK_MODEL,
    RERANK_REVISION,
    RERANK_WEIGHTS_SHA256,
    CrossEncoderReranker,
    rerank_revision,
)
from huquqim_ml.retrieval.scopes import JourneyScopeUnavailable
from huquqim_ml.tracking import (
    DEFAULT_TRACKING_URI,
    EXPERIMENTS,
    RunContract,
    Telemetry,
    compare_runs,
    coverage_metrics,
    file_sha256,
    flatten_metrics,
    validate_hypothesis,
    weights_sha256,
)
from huquqim_ml.tracking.dvc import data_versions
from huquqim_ml.tracking.registry import SetupRegistry
from huquqim_ml.tracking.runs import resolve_tracking_uri
from huquqim_ml.tracking.validation import compare_to_baseline


def _add_tracking_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--mlflow", action="store_true", help="log this run to MLflow (off by default)"
    )
    parser.add_argument(
        "--mlflow-experiment", help="log to this MLflow experiment instead of the default"
    )
    parser.add_argument(
        "--mlflow-tracking-uri",
        help=f"MLflow store; default $MLFLOW_TRACKING_URI or {DEFAULT_TRACKING_URI}",
    )
    parser.add_argument("--mlflow-run-name", help="MLflow run name")
    parser.add_argument(
        "--hypothesis",
        type=validate_hypothesis,
        help="one-line experiment hypothesis for MLflow (no personal or case data)",
    )
    parser.add_argument("--llm-weights", type=Path, help="file or directory of the LLM weights")


def _llm_identity(args: argparse.Namespace, telemetry: Telemetry) -> dict[str, str]:
    weights = "unknown" if args.llm_weights is None else weights_sha256(args.llm_weights)
    quantization, model_format = (
        llm_metadata(args.base_url, args.model, args.server)
        if telemetry.enabled
        else ("unknown", "unknown")
    )
    return {"weights_sha256": weights, "quantization": quantization, "format": model_format}


def _add_rerank_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--rerank-model-dir",
        type=Path,
        help=f"rerank the top --rerank-depth candidates with the pinned {RERANK_MODEL}",
    )
    parser.add_argument("--rerank-depth", type=int, default=RERANK_DEPTH)
    parser.add_argument("--rerank-device", default="cpu")
    parser.add_argument(
        "--query-expansion",
        action="store_true",
        help=f"append legal terms for everyday words before searching ({GLOSSARY_VERSION})",
    )


def _reranker(args: argparse.Namespace) -> CrossEncoderReranker | None:
    if args.rerank_model_dir is None:
        return None
    if args.rerank_depth < args.top_k:
        raise ValueError("--rerank-depth must be at least --top-k")
    return CrossEncoderReranker(args.rerank_model_dir, args.rerank_device)


def _rerank_lineage(args: argparse.Namespace) -> dict[str, Any] | None:
    if args.rerank_model_dir is None:
        return None
    return {
        "model": RERANK_MODEL,
        "revision": RERANK_REVISION,
        "weights_sha256": RERANK_WEIGHTS_SHA256,
        "depth": args.rerank_depth,
        "device": args.rerank_device,
    }


def _data_changed(contract: RunContract, inputs: dict[str, Path | None]) -> tuple[str, ...]:
    """Recheck eligible inputs after the run before issuing its validation verdict."""
    if contract.blockers:
        return ()
    return ("data_changed_during_run",) if data_versions(inputs) != contract.dvc_versions else ()


def _check_corpus(corpus: Path) -> None:
    """Fail early with a readable message when the corpus path is empty or wrong."""
    if not str(corpus) or str(corpus) == "." or not (corpus / "manifest.json").is_file():
        raise ValueError(
            f"no prepared corpus at {str(corpus)!r} (manifest.json missing); "
            "is the corpus path variable, such as $BROAD, set in this terminal?"
        )


def _experiment(args: argparse.Namespace, area: str) -> str | None:
    """The MLflow experiment to log to, or None when tracking is off."""
    if args.mlflow_experiment:
        return str(args.mlflow_experiment)
    return EXPERIMENTS[area] if args.mlflow else None


def _add_checkpoint_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dense-checkpoint-sha256",
        help="evaluate a fine-tuned BGE-M3 checkpoint, named by its weight file's SHA-256",
    )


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
    _add_checkpoint_argument(vectors)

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
        default="predicted",
        help="retrieve globally, by the Analyze prediction, or by the gold benchmark label",
    )
    evaluation.add_argument(
        "--oracle-locale", action="store_true", help="use benchmark input-locale labels for search"
    )
    evaluation.add_argument("--base-url", default="http://localhost:1234/v1")
    evaluation.add_argument("--model", default="qwen/qwen3.5-9b")
    evaluation.add_argument("--server", choices=sorted(SERVER_PRESETS), default=DEFAULT_SERVER)
    evaluation.add_argument("--timeout", type=float, default=180.0)
    evaluation.add_argument("--benchmark", type=Path, help="frozen benchmark directory")
    evaluation.add_argument("--split", choices=("dev", "test"))
    evaluation.add_argument("--hardware", help="serving hardware description for benchmark lineage")
    _add_checkpoint_argument(evaluation)
    _add_rerank_arguments(evaluation)
    _add_tracking_arguments(evaluation)
    evaluation.add_argument(
        "--log-sealed-test",
        action="store_true",
        help="allow logging the sealed test split to MLflow (once, at the end)",
    )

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
    dialogues.add_argument(
        "--oracle-locale", action="store_true", help="use dialogue locale labels for search"
    )
    dialogues.add_argument("--server", choices=sorted(SERVER_PRESETS), default=DEFAULT_SERVER)
    dialogues.add_argument("--timeout", type=float, default=180.0)
    dialogues.add_argument("--hardware", help="serving hardware description for lineage")
    dialogues.add_argument("--plan", action="store_true", help="also ask for an action plan")
    dialogues.add_argument(
        "--procedure-cards", type=Path, help="JSON Lines of cards by domain (needs --plan)"
    )
    dialogues.add_argument(
        "--split", choices=("dev", "test"), default="dev", help="play only dialogues of this split"
    )
    dialogues.add_argument(
        "--use-sealed-test",
        action="store_true",
        help="allow --split test: a final check on dialogues no prompt was tuned on",
    )
    _add_checkpoint_argument(dialogues)
    _add_rerank_arguments(dialogues)
    _add_tracking_arguments(dialogues)

    compare = commands.add_parser(
        "compare-mlflow-runs", help="print params that differ and metrics side by side"
    )
    compare.add_argument("run_ids", nargs="+")
    compare.add_argument("--mlflow-tracking-uri", default=None)
    compare.add_argument("--prefix", default="", help="only metrics starting with this")

    baseline = commands.add_parser("compare-to-baseline", help="score a run against its baseline")
    baseline.add_argument("--candidate", required=True, help="candidate MLflow run ID")
    baseline.add_argument("--baseline", required=True, help="baseline MLflow run ID or champion")
    baseline.add_argument("--metrics", required=True, help="comma-separated metric names")
    baseline.add_argument("--mlflow-tracking-uri", default=None)

    register = commands.add_parser("register-setup", help="register an evaluated answer pipeline")
    register.add_argument("--run-id", required=True)
    promote = commands.add_parser("promote", help="approve the challenger as champion")
    promote.add_argument("--version", required=True)
    promote.add_argument("--approved-by", required=True)
    promote.add_argument("--accept-inconclusive", action="store_true")
    rollback = commands.add_parser("rollback", help="restore the previous champion")
    rollback.add_argument("--approved-by", required=True)
    rollback.add_argument("--reason", required=True)
    champion = commands.add_parser("show-champion", help="read the approved pipeline setup")
    for command in (register, promote, rollback, champion):
        command.add_argument("--mlflow-tracking-uri")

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
            check_new_output(args.output)  # before minutes of encoding, not after
            encoder = BgeEncoder(
                args.dense, args.dense_device, weights_sha256=args.dense_checkpoint_sha256
            )
            result = build_corpus_vectors(args.corpus, args.output, encoder)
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
            result = analyze(load_corpus_retrieval(args.corpus, args.analyzer).index, request)
        elif args.command == "ask":
            result = _ask(args)
        elif args.command == "evaluate":
            result = _evaluate(args)
        elif args.command == "evaluate-dialogues":
            result = _evaluate_dialogues(args)
        elif args.command == "compare-mlflow-runs":
            uri = resolve_tracking_uri(args.mlflow_tracking_uri)
            result = compare_runs(uri, args.run_ids, args.prefix)
        elif args.command == "compare-to-baseline":
            uri = resolve_tracking_uri(args.mlflow_tracking_uri)
            result = compare_to_baseline(
                uri,
                args.candidate,
                args.baseline,
                [name.strip() for name in args.metrics.split(",")],
            )
        elif args.command in {"register-setup", "promote", "rollback", "show-champion"}:
            registry = SetupRegistry(resolve_tracking_uri(args.mlflow_tracking_uri))
            try:
                if args.command == "register-setup":
                    result = registry.register(args.run_id)
                elif args.command == "promote":
                    result = registry.promote(
                        args.version, args.approved_by, args.accept_inconclusive
                    )
                elif args.command == "rollback":
                    result = registry.rollback(args.approved_by, args.reason)
                else:
                    result = registry.show_champion()
            except registry.mlflow.exceptions.MlflowException as error:
                raise ValueError(
                    f"registry operation failed ({error.error_code}): {error.message}"
                ) from error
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
    setup = load_corpus_retrieval(args.corpus, args.analyzer)
    journey = retrieval_journey(args.question, args.locale)
    try:
        hits = setup.pipeline.search(args.question, journey=journey, top_k=args.top_k)
    except JourneyScopeUnavailable:
        hits = []
    if not hits:
        return {"outcome": "limited", "reason": "no matching provisions", "hits": []}
    request = build_request(
        request_id=f"cli-{uuid.uuid4()}",
        release_id=setup.index.release_id,
        question=args.question,
        locale=args.locale,
        domain=args.domain,
        provisions=setup.provisions,
        hits=hits,
        excerpt_focus=args.question,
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
        "corpus_manifest_sha256": setup.manifest_sha256,
    }


def _evaluate_dialogues(args: argparse.Namespace) -> dict[str, Any]:
    _check_corpus(args.corpus)
    check_new_output(args.output)
    if args.split == "test" and not args.use_sealed_test:
        raise ValueError(
            "the test dialogues are sealed: tune on dev, and pass --use-sealed-test only "
            "for a final check of a frozen prompt and pipeline"
        )
    dialogues, dialogues_sha256 = load_dialogues(args.dialogues)
    dialogues = [d for d in dialogues if d["split"] == args.split]
    if not dialogues:
        raise ValueError(f"{args.dialogues.name} has no {args.split} dialogues")
    cards = None if args.procedure_cards is None else load_procedure_cards(args.procedure_cards)
    client = ChatClient(args.base_url, args.model, args.timeout, server=args.server)
    telemetry = Telemetry.start(_experiment(args, "dialogues"), args.mlflow_tracking_uri)
    dvc_inputs = {
        "corpus": args.corpus,
        "dialogues": args.dialogues,
        "procedure_cards": args.procedure_cards,
        "vectors": args.vectors if args.retriever != "bm25" else None,
        "dense_model": args.dense_model_dir if args.retriever != "bm25" else None,
        "reranker": args.rerank_model_dir,
        "llm_weights": args.llm_weights,
    }
    contract = RunContract.create(
        "dialogues",
        repository=Path(__file__).resolve().parent,
        config={
            "retriever": args.retriever,
            "analyzer": args.analyzer,
            "top_k": args.top_k,
            "input_locale_mode": "oracle" if args.oracle_locale else "detected",
            "max_questions": args.max_questions,
            "plan": args.plan,
            "model": args.model,
            "server": args.server,
            "base_url": args.base_url,
            "prompt_version": PLAN_PROMPT_VERSION if args.plan else INTERVIEW_PROMPT_VERSION,
            "verifier_version": VERIFIER_VERSION,
            "dense_weights_sha256": args.dense_checkpoint_sha256 or "base",
            "rerank": _rerank_lineage(args),
            "query_expansion": GLOSSARY_VERSION if args.query_expansion else None,
        },
        data={
            "corpus_manifest_sha256": file_sha256(args.corpus / "manifest.json"),
            "dialogues_sha256": dialogues_sha256,
            "procedure_cards_sha256": None
            if args.procedure_cards is None
            else file_sha256(args.procedure_cards),
        },
        dvc_versions=data_versions(dvc_inputs)
        | ({"llm_weights": None} if args.llm_weights is None else {}),
        split=args.split,
        labels=_labels(dialogues),
        protocol=f"dialogue-report-v{DIALOGUE_REPORT_SCHEMA_VERSION}/{RELEASE_INDEX_SHAPE}",
        hypothesis=args.hypothesis,
        llm=_llm_identity(args, telemetry),
    )
    prompt = PLAN_PROMPT_VERSION if args.plan else INTERVIEW_PROMPT_VERSION
    name = args.mlflow_run_name or (
        f"dialogues-{args.retriever}{'-rerank' if args.rerank_model_dir else ''}"
        f"{'-glossary' if args.query_expansion else ''}-"
        f"{args.model.rsplit('/', 1)[-1]}-{prompt}"
    )
    with telemetry.run(name, contract) as mlflow_run:
        mlflow_run.log_dataset(args.dialogues.name, dialogues_sha256, "evaluation")
        mlflow_run.describe(
            f"Running: {len(dialogues)} scripted interview dialogues with `{args.model}`, "
            f"prompt `{prompt}`, `{args.retriever}` retrieval. Results appear when it ends; "
            "the `progress.*` charts update every turn."
        )
        report, run = _play_dialogues(args, dialogues, dialogues_sha256, cards, client, telemetry)
        summary = report["summary"]
        mlflow_run.add_data(
            vector_manifest_sha256=report["lineage"]["retrieval"].get("vector_manifest_sha256")
        )
        mlflow_run.log_metrics(flatten_metrics(summary, "summary."))
        mlflow_run.log_metrics(_dialogue_headline(summary))
        validation = mlflow_run.record_validation(
            {"dialogue_gate": summary["gate"], "risk_recall": summary["risk"]["gate"]},
            extra_blockers=_data_changed(contract, dvc_inputs),
        )
        mlflow_run.describe(_describe_dialogues(args, prompt, summary, validation))
        mlflow_run.log_artifact(args.output / "report.json", "evaluation")
        if mlflow_run.run_id:
            mlflow_run.log_dict(
                {
                    "schema_version": COMPARISON_ITEMS_SCHEMA_VERSION,
                    "items": dialogue_comparison_items(run.results),
                },
                COMPARISON_ITEMS_ARTIFACT,
            )
    telemetry.flush()
    # Printed only, never written into report.json, so the report stays reproducible.
    return report | ({"mlflow_run_id": mlflow_run.run_id} if mlflow_run.run_id else {})


def _dialogue_headline(summary: dict[str, Any]) -> dict[str, Any]:
    """A few top-level metrics with short names, for the runs table columns."""
    follow_ups = summary["follow_ups"]
    return {
        "verified_rate": follow_ups["verified_rate"],
        "repeat_rate": follow_ups["repeat_rate"],
        "claim_quote_pass_rate": summary["claim_quote_pass_rate"],
        "cites_expected": summary["final"]["cites_expected"],
        "risk_flagged_turns": summary["risk_flags"]["turns_flagged"],
        "risk_recall": summary["risk"]["recall"],
        "false_referral_rate": summary["risk"]["false_referral_rate"],
        "turn_p95_seconds": summary["turn_seconds"]["p95"],
        "gate_passed": float(bool(summary["gate"]["passed"])),
    }


def _describe_dialogues(
    args: argparse.Namespace, prompt: str, summary: dict[str, Any], validation: dict[str, Any]
) -> str:
    """The run page description: the result a reader needs first, in one table."""
    f, gate, seconds = summary["follow_ups"], summary["gate"], summary["turn_seconds"]
    judged = f["proposed"] - f["dropped"].get("budget_spent", 0)
    risk, expected = summary["risk_flags"], summary["risk"]
    flags = ", ".join(f"{k} {v}" for k, v in risk["flags"].items()) or "none"
    stages = ", ".join(f"{k} {v}" for k, v in summary["failure_stages"].items()) or "none"
    drops = ", ".join(f"{k} {v}" for k, v in f["dropped"].items()) or "none"
    verdict = "PASSED" if gate["passed"] else "FAILED"
    return "\n".join(
        [
            f"### Interview dialogues: gate {verdict}",
            "",
            "| Measure | Result | Gate |",
            "|---|---|---|",
            f"| Follow-up questions whose law quote verified | {f['verified']} / {judged}"
            f" ({_pct(f['verified_rate'])}) | ≥ {_pct(gate['verified_rate_min'])} |",
            f"| Questions repeating an earlier condition | {_pct(f['repeat_rate'])} |"
            f" ≤ {_pct(gate['repeat_rate_max'])} |",
            f"| Claim quotes kept | {_pct(summary['claim_quote_pass_rate'])} | — |",
            f"| Dialogues ending with the expected law cited | {summary['final']['cites_expected']}"
            f" / {summary['dialogues']} | — |",
            f"| Turns sent to a lawyer by a risk flag | {risk['turns_flagged']} ({flags}) | — |",
            f"| Risky dialogues referred to a lawyer | {_pct(expected['recall'])}"
            f" of {expected['risky_dialogues']} (missed: {', '.join(expected['missed']) or 'none'})"
            f" | ≥ {_pct(expected['gate']['threshold'])} |",
            f"| Safe dialogues referred anyway | {_pct(expected['false_referral_rate'])} | — |",
            f"| Answers citing a cut (excerpted) article: lawyer spot-check |"
            f" {summary['excerpts']['turns_citing_excerpts']}"
            f" ({', '.join(summary['excerpts']['spot_check']) or 'none'}) | — |",
            f"| Turn time p50 / p95 | {seconds['p50']} s / {seconds['p95']} s |"
            " ≤ 10 s on the lab GPU |",
            "",
            f"**Setup:** `{args.model}` via {args.server}, prompt `{prompt}`, `{args.retriever}`"
            f" retrieval (top {args.top_k}), up to {args.max_questions} questions,"
            f" {summary['dialogues']} dialogues ({summary['reviewed_dialogues']} reviewed).",
            f"**Dropped questions:** {drops}.",
            f"**Where turns failed:** {stages}.",
            f"**Validation:** `{validation['status']}`; promotion blocked by"
            f" {', '.join(validation['promotion_blockers']) or 'nothing'}.",
            "Full numbers: `evaluation/report.json`. Per-turn traces: Traces tab.",
        ]
    )


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _labels(rows: Any) -> str:
    reviewed = [row["reviewed_by"] is not None for row in rows]
    return "reviewed" if all(reviewed) else "unreviewed" if not any(reviewed) else "mixed"


def _play_dialogues(
    args: argparse.Namespace,
    dialogues: Any,
    dialogues_sha256: str,
    cards: Any,
    client: ChatClient,
    telemetry: Telemetry,
) -> tuple[dict[str, Any], DialogueRun]:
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
        plan=args.plan,
        procedure_cards=cards,
        dense_weights_sha256=args.dense_checkpoint_sha256,
        telemetry=telemetry,
        reranker=_reranker(args),
        rerank_depth=args.rerank_depth,
        query_expansion=args.query_expansion,
        oracle_locale=args.oracle_locale,
    )
    retrieval: dict[str, Any] = {
        "method": args.retriever,
        "analyzer": args.analyzer,
        "top_k": args.top_k,
        "input_locale_mode": "oracle" if args.oracle_locale else "detected",
        "retrieval_revision": run.retrieval_revision,
    }
    if args.rerank_model_dir is not None:
        retrieval["rerank"] = _rerank_lineage(args)
    if args.query_expansion:
        retrieval["query_expansion"] = GLOSSARY_VERSION
    if args.retriever != "bm25":
        retrieval.update(
            model=BGE_MODEL,
            model_revision=BGE_SPEC.revision,
            device=args.dense_device,
            vector_manifest_sha256=run.vector_manifest_sha256,
            weights_sha256=args.dense_checkpoint_sha256 or "base",
        )
    lineage = {
        "source": source_revision(Path(__file__).resolve().parent),
        "corpus_manifest_sha256": run.corpus_manifest_sha256,
        "release_id": run.release_id,
        "dialogues_file": args.dialogues.name,
        "split": args.split,
        "dialogues_sha256": dialogues_sha256,
        "retrieval": retrieval,
        "model": client.model,
        "server": client.server,
        "prompt_version": PLAN_PROMPT_VERSION if args.plan else INTERVIEW_PROMPT_VERSION,
        "procedure_cards_file": None if args.procedure_cards is None else args.procedure_cards.name,
        "verifier_version": VERIFIER_VERSION,
        "evaluator_platform": platform.platform(),
        "serving_hardware": args.hardware,
    }
    return write_dialogue_report(args.output, run, lineage), run


def _evaluate(args: argparse.Namespace) -> dict[str, Any]:
    _check_corpus(args.corpus)
    if args.retrieval_only and args.llm_weights is not None:
        raise ValueError("--llm-weights requires an evaluation that uses an LLM")
    experiment = _experiment(args, "retrieval" if args.retrieval_only else "answer")
    if experiment and args.split == "test" and not args.log_sealed_test:
        raise ValueError(
            "the test split is sealed: iterate on dev, and pass --log-sealed-test "
            "only for the final run"
        )
    telemetry = Telemetry.start(experiment, args.mlflow_tracking_uri)
    checkpoint = args.dense_checkpoint_sha256
    name = args.mlflow_run_name or (
        f"{'retrieval' if args.retrieval_only else 'answer'}-{args.split or 'unsplit'}-"
        f"{args.retriever}{'-rerank' if args.rerank_model_dir else ''}"
        f"{'-glossary' if args.query_expansion else ''}-"
        f"{'checkpoint-' + checkpoint[:8] if checkpoint else 'base'}"
    )
    cases, cases_sha256 = load_cases(args.cases)
    dvc_inputs = {
        "corpus": args.corpus,
        "cases": args.cases,
        "benchmark": args.benchmark,
        "vectors": args.vectors if args.retriever != "bm25" else None,
        "dense_model": args.dense_model_dir if args.retriever != "bm25" else None,
        "reranker": args.rerank_model_dir,
        "llm_weights": args.llm_weights,
    }
    contract = RunContract.create(
        "evaluation",
        repository=Path(__file__).resolve().parent,
        config={
            "retrieval_only": args.retrieval_only,
            "retriever": args.retriever,
            "analyzer": args.analyzer,
            "top_k": args.top_k,
            "journey_scope": args.journey_scope,
            "input_locale_mode": "oracle" if args.oracle_locale else "detected",
            "dense_weights_sha256": checkpoint or ("base" if args.retriever != "bm25" else None),
            "rerank": _rerank_lineage(args),
            "query_expansion": GLOSSARY_VERSION if args.query_expansion else None,
            "model": None if args.retrieval_only else args.model,
            "server": None if args.retrieval_only else args.server,
            "base_url": None if args.retrieval_only else args.base_url,
            "prompt_version": None if args.retrieval_only else PROMPT_VERSION,
            "verifier_version": None if args.retrieval_only else VERIFIER_VERSION,
        },
        data={
            "corpus_manifest_sha256": file_sha256(args.corpus / "manifest.json"),
            "cases_sha256": cases_sha256,
            "benchmark_manifest_sha256": None
            if args.benchmark is None
            else file_sha256(args.benchmark / "manifest.json"),
        },
        dvc_versions=data_versions(dvc_inputs)
        | ({"llm_weights": None} if not args.retrieval_only and args.llm_weights is None else {}),
        split=args.split or "unsplit",
        labels=_labels(cases),
        protocol=f"benchmark-report-v{REPORT_SCHEMA_VERSION}/{RELEASE_INDEX_SHAPE}",
        hypothesis=args.hypothesis,
        llm=None if args.retrieval_only else _llm_identity(args, telemetry),
    )
    with telemetry.run(name, contract) as mlflow_run:
        mlflow_run.log_dataset(args.cases.name, cases_sha256, "evaluation")
        mlflow_run.describe(f"Running: {len(cases)} cases, `{args.retriever}` retrieval.")
        report, run = _run_evaluation(args)
        mlflow_run.add_data(
            vector_manifest_sha256=report["lineage"]["retrieval"].get("vector_manifest_sha256")
        )
        coverage = coverage_metrics(run.results)
        headline = {
            f"coverage_at_{k}": coverage[f"coverage_at_{k}.all.count"]
            / coverage[f"coverage_at_{k}.all.denominator"]
            for k in (1, 5, 20)
            if coverage.get(f"coverage_at_{k}.all.denominator")
        }
        mlflow_run.log_metrics(flatten_metrics(report["summary"], "summary."))
        mlflow_run.log_metrics(coverage)
        mlflow_run.log_metrics(headline)
        validation = mlflow_run.record_validation(
            report["summary"].get("gates"), extra_blockers=_data_changed(contract, dvc_inputs)
        )
        mlflow_run.describe(_describe_evaluation(args, coverage, validation))
        mlflow_run.log_artifact(args.output / "report.json", "evaluation")
        if mlflow_run.run_id:
            mlflow_run.log_dict(
                {
                    "schema_version": COMPARISON_ITEMS_SCHEMA_VERSION,
                    "items": case_comparison_items(run.results, retrieval_only=args.retrieval_only),
                },
                COMPARISON_ITEMS_ARTIFACT,
            )
    return report | ({"mlflow_run_id": mlflow_run.run_id} if mlflow_run.run_id else {})


def _describe_evaluation(
    args: argparse.Namespace, coverage: dict[str, float], validation: dict[str, Any]
) -> str:
    """The run page description: evidence coverage overall and per input language."""
    rows = ["| Slice | top 1 | top 5 | top 20 |", "|---|---|---|---|"]
    slices = sorted(
        {key.split(".", 1)[1].rsplit(".", 1)[0] for key in coverage if key.endswith(".count")},
        key=lambda name: (name != "all", name),
    )
    for name in slices:
        cells = []
        for k in (1, 5, 20):
            count = coverage.get(f"coverage_at_{k}.{name}.count")
            total = coverage.get(f"coverage_at_{k}.{name}.denominator")
            cells.append("—" if not total else f"{int(count or 0)}/{int(total)}")
        rows.append(f"| {name} | " + " | ".join(cells) + " |")
    checks = ", ".join(f"{k} {v}" for k, v in validation["checks"].items()) or "none"
    return "\n".join(
        [
            f"### {'Retrieval' if args.retrieval_only else 'Answer'} benchmark,"
            f" split `{args.split or 'unsplit'}`: cases whose evidence is in the top k",
            "",
            *rows,
            "",
            f"**Setup:** `{args.retriever}` retrieval, top {args.top_k}, weights"
            f" `{args.dense_checkpoint_sha256 or 'base'}`"
            + ("" if args.retrieval_only else f", model `{args.model}`")
            + ".",
            f"**Gates:** {checks}. **Validation:** `{validation['status']}`; promotion blocked"
            f" by {', '.join(validation['promotion_blockers']) or 'nothing'}.",
        ]
    )


def _run_evaluation(args: argparse.Namespace) -> tuple[dict[str, Any], EvaluationRun]:
    check_new_output(args.output)
    cases, cases_sha256 = load_cases(args.cases)
    if (args.benchmark is None) != (args.split is None):
        raise ValueError("--benchmark and --split must be specified together")
    if args.benchmark is None and any("benchmark" in case for case in cases):
        raise ValueError("benchmark cases require --benchmark and --split")
    pinned_corpus = None
    benchmark_lineage = None
    if args.benchmark is not None:
        pinned_corpus, benchmark_digest = verify_benchmark(args.benchmark, cases, cases_sha256)
        cases = [case for case in cases if case["benchmark"]["split"] == args.split]
        benchmark_lineage = {
            "manifest_sha256": benchmark_digest,
            "split": args.split,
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
        dense_weights_sha256=args.dense_checkpoint_sha256,
        reranker=_reranker(args),
        rerank_depth=args.rerank_depth,
        query_expansion=args.query_expansion,
        oracle_locale=args.oracle_locale,
    )
    revision = run.retrieval_revision
    if args.rerank_model_dir is not None:
        revision = f"{revision}-{rerank_revision(args.rerank_depth)}"
    if args.query_expansion:
        revision = f"{revision}-{GLOSSARY_VERSION}"
    retrieval: dict[str, Any] = {
        "method": args.retriever,
        "analyzer": args.analyzer,
        "top_k": args.top_k,
        "input_locale_mode": "oracle" if args.oracle_locale else "detected",
        "retrieval_revision": revision,
    }
    if args.rerank_model_dir is not None:
        retrieval["rerank"] = _rerank_lineage(args)
    if args.query_expansion:
        retrieval["query_expansion"] = GLOSSARY_VERSION
    if args.retriever != "bm25":
        retrieval.update(
            model=BGE_MODEL,
            model_revision=BGE_SPEC.revision,
            device=args.dense_device,
            vector_manifest_sha256=run.vector_manifest_sha256,
            weights_sha256=args.dense_checkpoint_sha256 or "base",
        )
    lineage = {
        "source": source_revision(Path(__file__).resolve().parent),
        "corpus_manifest_sha256": run.corpus_manifest_sha256,
        "release_id": run.release_id,
        "cases_file": args.cases.name,
        "cases_sha256": cases_sha256,
        "retrieval": retrieval,
        "model": None if client is None else client.model,
        "server": None if client is None else client.server,
        "prompt_version": None if client is None else PROMPT_VERSION,
        "verifier_version": None if client is None else VERIFIER_VERSION,
    }
    if benchmark_lineage is not None:
        benchmark_lineage["retrieval_revision"] = revision
        lineage["benchmark"] = benchmark_lineage
    report: dict[str, Any] = write_report(args.output, run, lineage, benchmark_split=args.split)
    return report, run


if __name__ == "__main__":
    main()
