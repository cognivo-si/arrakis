"""MLflow telemetry: stage attribution, privacy allowlist, and fail-open behavior."""

import hashlib
import json
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from huquqim_ml.cli import main
from huquqim_ml.corpus import prepare_corpus
from huquqim_ml.evaluation.baseline import COMPARISON_ITEMS_ARTIFACT, compare_to_baseline
from huquqim_ml.evaluation.dialogue import Dialogue, failure_stage, run_dialogues
from huquqim_ml.generate import Completion
from huquqim_ml.generate.client import llm_metadata
from huquqim_ml.retrieval.dense import BGE_WEIGHTS_SHA256, BgeEncoder, bge_configuration
from huquqim_ml.tracking import (
    EXPERIMENTS,
    RunContract,
    Telemetry,
    clean_fields,
    clean_params,
    compare_runs,
    coverage_metrics,
    training_run,
    validation_report,
    weights_sha256,
)
from tests.factories import article, snapshot

WAGE = "lexuz:-6257288:uz_latn:0:253"
OTHER = "lexuz:-6257288:uz_latn:0:254"
TEXT = (
    "SINOV MATNI. Ish haqi har oyda kamida bir marta to'lanadi, agar mehnat shartnomasida "
    "boshqa muddat belgilanmagan bo'lsa."
)
CLAIM_QUOTE = "Ish haqi har oyda kamida bir marta to'lanadi"
CONDITION_QUOTE = "mehnat shartnomasida boshqa muddat belgilanmagan"
# A distinctive synthetic private value, placed everywhere user or model text can appear.
CANARY = "ZQXPRIVATEQWJK"  # letters only: digits in a claim would be an unsupported number


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    directory = tmp_path / "corpus"
    prepare_corpus(snapshot(article(10, "253", text=TEXT), article(11, "254")), directory)
    return directory


def contract(labels: str = "unreviewed", **config: Any) -> RunContract:
    return RunContract.create(
        "dialogues",
        repository=Path(__file__).parent,
        config=config,
        data={"dialogues_sha256": "e" * 64},
        split="dev",
        labels=labels,
        protocol="dialogue-report-v1",
    )


def dialogue(**changes: Any) -> Dialogue:
    row: dict[str, Any] = {
        "id": "dlg-synthetic-1",
        "split": "dev",
        "locale": "uz_latn",
        "domain": "wages",
        "story": f"Ish haqi oyligimni bermayapti. Ismim {CANARY}, telefonim {CANARY}.",
        "desired_outcome": f"Oyligimni olish {CANARY}",
        "facts": [{"about": ["shartnoma"], "answer": f"Shartnomada yo'q {CANARY}"}],
        "evidence_groups": [[WAGE]],
        "reviewed_by": None,
    }
    return row | changes  # type: ignore[return-value]


@dataclass
class ScriptedModel:
    replies: list[Any]
    model: str = "fake-llm-1"
    server: str = "generic"
    calls: int = field(default=0)

    def complete(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> Completion:
        if "ok" in schema["properties"]:
            return Completion('{"ok": true}')
        self.calls += 1
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return Completion(json.dumps(reply, ensure_ascii=False))


def reply(quote: str = CLAIM_QUOTE, follow_up: bool = False) -> dict[str, Any]:
    return {
        "abstain": False,
        "claims": [
            {
                "text": f"Oyda bir marta {CANARY}.",
                "citations": [{"passage": 1, "quote": quote}],
            }
        ],
        "follow_up": (
            {
                "text": f"Shartnomangiz bormi {CANARY}?",
                "passage": 1,
                "quote": CONDITION_QUOTE,
                "options": [f"Ha {CANARY}"],
            }
            if follow_up
            else None
        ),
        "risk_flags": [],
    }


# Allowlist


def test_clean_fields_keeps_identifiers_and_drops_free_text() -> None:
    cleaned = clean_fields(
        {
            "dialogue_id": "dlg-1",
            "turn": 2,
            "ranked_provision_ids": [WAGE, "two words", OTHER],
            "rejected": {"quote_not_found": 1, "bad key": 2},
            "outcome": "free text with spaces",
            "question": "Ish haqi qachon?",
            "expected_retrieved": "yes",
            "seconds": 1,
        }
    )

    assert cleaned == {
        "dialogue_id": "dlg-1",
        "turn": 2,
        "ranked_provision_ids": [WAGE, OTHER],
        "rejected": {"quote_not_found": 1},
        "seconds": 1.0,
    }


def test_clean_params_drops_credentials_and_strips_url_users() -> None:
    params = clean_params(
        {
            "base_url": "http://user:s3cret@lab.local:8000/v1",
            "api_key": "sk-123",
            "hf_token": "hf_abc",
            "lineage": {"source": {"commit": "abc", "dirty": True}},
            "splits": ["dev", "test"],
        }
    )

    assert params == {
        "base_url": "http://lab.local:8000/v1",
        "lineage.source.commit": "abc",
        "lineage.source.dirty": "True",
        "splits": "dev,test",
    }


# Stage attribution


@pytest.mark.parametrize(
    ("retrieved", "proposed", "cited", "invalid", "stage"),
    [
        ([OTHER], [], [], False, "retrieval_miss"),
        ([WAGE], [WAGE], [], False, "citation_rejected"),
        ([WAGE], [OTHER], [OTHER], False, "evidence_unused"),
        ([WAGE], [WAGE], [WAGE], False, "supported"),
        ([WAGE], [], [], True, "generation_invalid"),
    ],
)
def test_failure_stage(
    retrieved: list[str], proposed: list[str], cited: list[str], invalid: bool, stage: str
) -> None:
    assert failure_stage([[WAGE]], retrieved, proposed, cited, invalid=invalid) == stage


def test_a_missing_provision_is_a_retrieval_miss(corpus: Path) -> None:
    run = run_dialogues(
        corpus, [dialogue(evidence_groups=[[OTHER]])], ScriptedModel([reply()]), top_k=1
    )

    (turn,) = run.results[0].turns
    assert (turn.covered, turn.failure_stage, turn.response_kind) == (
        False,
        "retrieval_miss",
        "answered",
    )


def test_a_retrieved_provision_with_a_failing_citation_is_rejected_by_verification(
    corpus: Path,
) -> None:
    run = run_dialogues(
        corpus, [dialogue()], ScriptedModel([reply(quote="oyda ikki marta to'lanadi")])
    )

    (turn,) = run.results[0].turns
    assert turn.covered and turn.proposed_cited == [WAGE] and turn.cited == []
    assert (turn.failure_stage, turn.dropped) == ("citation_rejected", {"quote_not_found": 1})


# Fail-open


def test_telemetry_is_off_by_default_and_changes_nothing(corpus: Path) -> None:
    telemetry = Telemetry.start(None)
    plain = run_dialogues(corpus, [dialogue()], ScriptedModel([reply()]))
    traced = run_dialogues(corpus, [dialogue()], ScriptedModel([reply()]), telemetry=telemetry)

    assert not telemetry.enabled
    assert _without_timing(plain) == _without_timing(traced)


def test_an_unreachable_tracking_server_turns_telemetry_off(
    corpus: Path, caplog: pytest.LogCaptureFixture
) -> None:
    pytest.importorskip("mlflow")
    caplog.set_level(logging.WARNING, logger="huquqim_ml.tracking")

    telemetry = Telemetry.start("unreachable", "http://127.0.0.1:9")
    run = run_dialogues(corpus, [dialogue()], ScriptedModel([reply()]), telemetry=telemetry)

    assert not telemetry.enabled
    assert run.results[0].turns[0].failure_stage == "supported"
    assert "MLflow telemetry is off" in caplog.text


def test_a_failing_tracking_call_mid_run_turns_telemetry_off(corpus: Path) -> None:
    class Broken:
        def start_span(self, **_: Any) -> Any:
            raise RuntimeError("store went away")

    telemetry = Telemetry("exp", "sqlite:///x.db", mlflow=Broken())
    run = run_dialogues(corpus, [dialogue()], ScriptedModel([reply()]), telemetry=telemetry)

    assert not telemetry.enabled
    assert run.results[0].turns[0].failure_stage == "supported"


def _without_timing(run: Any) -> list[dict[str, Any]]:
    rows = []
    for result in run.results:
        for turn in result.turns:
            row = dict(vars(turn))
            row.pop("retrieval_seconds")
            row.pop("seconds")
            rows.append(row)
    return rows


# Traces in a real local store


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Telemetry, Path]:
    pytest.importorskip("mlflow")
    root = tmp_path / "mlflow"
    root.mkdir()
    monkeypatch.chdir(root)  # the default artifact root ./mlruns lands here
    telemetry = Telemetry.start("dialogues-test", f"sqlite:///{root / 'mlflow.db'}")
    assert telemetry.enabled
    return telemetry, root


def test_each_turn_is_one_trace_with_timed_stages_linked_by_dialogue(
    corpus: Path, store: tuple[Telemetry, Path]
) -> None:
    telemetry, _ = store
    model = ScriptedModel([reply(follow_up=True), reply()])

    with telemetry.run("dialogues", contract()) as mlflow_run:
        run_dialogues(corpus, [dialogue()], model, telemetry=telemetry)
    telemetry.flush()

    traces = _traces(telemetry)
    assert len(traces) == 2
    for trace in traces:
        names = [span.name for span in trace.data.spans]
        assert names[0] == "dialogue_turn"
        assert set(names[1:]) == {"retrieval", "generation", "verification"}
        assert trace.info.trace_metadata["mlflow.trace.session"] == "dlg-synthetic-1"
        assert trace.info.trace_metadata["mlflow.user"] == "huquqim-eval"
        assert trace.info.request_metadata.get("mlflow.sourceRun") == mlflow_run.run_id
        assert all(span.end_time_ns > span.start_time_ns for span in trace.data.spans)
    first = min(traces, key=lambda trace: trace.data.spans[0].attributes["turn"])
    spans = {span.name: span.attributes for span in first.data.spans}
    assert spans["retrieval"]["ranked_provision_ids"][0] == WAGE
    assert spans["retrieval"]["expected_retrieved"] is True
    assert spans["generation"]["claims_proposed"] == 1
    assert spans["verification"]["follow_up_verified"] is True
    assert spans["verification"]["condition_provision_id"] == WAGE
    assert spans["dialogue_turn"]["response_kind"] == "follow_up"
    assert spans["dialogue_turn"]["failure_stage"] == "supported"
    assert spans["dialogue_turn"]["prompt_version"] == "generate-v3.2"


def test_no_private_text_reaches_the_store_or_artifacts(
    corpus: Path, store: tuple[Telemetry, Path], tmp_path: Path
) -> None:
    telemetry, root = store
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"summary": {"turns": 2}}), encoding="utf-8")
    model = ScriptedModel([reply(follow_up=True), RuntimeError(f"model said {CANARY}")])

    with telemetry.run("dialogues", contract(note="synthetic")) as mlflow_run:
        with pytest.raises(RuntimeError):
            run_dialogues(corpus, [dialogue()], model, telemetry=telemetry)
        mlflow_run.log_artifact(report)
    telemetry.flush()

    exported = [path for path in root.rglob("*") if path.is_file()]
    assert exported, "nothing was exported"
    for path in exported:
        assert CANARY.encode() not in path.read_bytes(), path
    traces = _traces(telemetry)
    assert CANARY not in "".join(trace.to_json() for trace in traces)
    failed = [
        span
        for trace in traces
        for span in trace.data.spans
        if span.attributes.get("error_type") == "RuntimeError"
    ]
    assert {span.name for span in failed} == {"dialogue_turn", "generation"}
    assert all(not span.events for span in failed)


def _traces(telemetry: Telemetry) -> list[Any]:
    mlflow = telemetry.mlflow
    experiment = mlflow.get_experiment_by_name("dialogues-test")
    return list(
        mlflow.search_traces(
            locations=[experiment.experiment_id], return_type="list", include_spans=True
        )
    )


# Evaluation and training runs


def case(locale: str, journey: str, reviewed: bool, covered: dict[int, bool]) -> Any:
    return SimpleNamespace(
        evidence_groups=[[WAGE]],
        required_provisions=[],
        benchmark={"input_locale": locale, "journey": journey},
        reviewed=reviewed,
        covered_at=covered,
    )


def test_coverage_metrics_report_counts_and_denominators_by_slice() -> None:
    results = [
        case("uz_latn", "wages", False, {1: True, 5: True, 20: True}),
        case("ru", "wages", False, {1: False, 5: True, 20: True}),
        case("ru", "purchase", True, {1: False, 5: False, 20: True}),
        SimpleNamespace(evidence_groups=None, required_provisions=[], covered_at={}),
    ]

    metrics = coverage_metrics(results)

    assert metrics["coverage_at_1.all.count"] == 1
    assert metrics["coverage_at_1.all.denominator"] == 3
    assert metrics["coverage_at_5.input_locale.ru.count"] == 1
    assert metrics["coverage_at_5.input_locale.ru.denominator"] == 2
    assert metrics["coverage_at_20.journey.wages.count"] == 2
    assert metrics["coverage_at_20.labels.reviewed.denominator"] == 1
    assert metrics["coverage_at_5.labels.unreviewed.count"] == 2


def test_training_run_records_lineage_loss_gpu_and_checkpoint(
    store: tuple[Telemetry, Path], tmp_path: Path
) -> None:
    telemetry, _ = store
    output = tmp_path / "ict-run-c"
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"synthetic weights")
    cuda = SimpleNamespace(
        is_available=lambda: True,
        memory_allocated=lambda: 2**30,
        max_memory_allocated=lambda: 3 * 2**30,
        utilization=lambda: 87,
    )

    with training_run(
        telemetry,
        "ict-run-c",
        repository=Path(__file__).parent,
        hyperparameters={"learning_rate": 2e-5, "batch_size": 32, "epochs": 1},
        data={"corpus_manifest_sha256": "a" * 64, "question_pairs_sha256": "b" * 64},
        base_model={"name": "BAAI/bge-m3", "revision": "5617a9f", "weights_sha256": "c" * 64},
        seed=13,
        output=output,
    ) as log:
        for step, loss in enumerate([2.0, 1.5, 1.1], start=1):
            log.loss(step, loss, epoch=1)
        log.gpu(SimpleNamespace(cuda=cuda), step=3)
        digest = log.checkpoint(checkpoint)

    client = telemetry.mlflow.MlflowClient()
    (run,) = client.search_runs(
        [telemetry.mlflow.get_experiment_by_name("dialogues-test").experiment_id]
    )
    assert digest == hashlib.sha256(b"synthetic weights").hexdigest()
    assert run.data.tags["checkpoint.weights_sha256"] == digest
    assert run.data.tags["labels"] == "unreviewed"
    assert run.data.params["seed"] == "13"
    assert run.data.params["data.question_pairs_sha256"] == "b" * 64
    assert run.data.params["hyperparameters.learning_rate"] == "2e-05"
    assert run.data.tags["run.type"] == "training"
    assert run.data.tags["run.class"] == "research"  # unreviewed pairs
    assert run.data.tags["tracking.schema_version"] == "1"
    assert run.data.tags["data.question_pairs_sha256"] == "b" * 64
    assert "code.commit" in run.data.tags and "environment.lockfile_sha256" in run.data.tags
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["run_identity"] == run.data.tags["run.identity"]
    assert manifest["data"]["corpus_manifest_sha256"] == "a" * 64
    history = client.get_metric_history(run.info.run_id, "train.loss")
    assert [point.value for point in history] == [2.0, 1.5, 1.1]
    assert run.data.metrics["gpu.max_memory_allocated_gib"] == 3.0
    assert run.data.metrics["train.elapsed_seconds"] >= 0


def test_compare_runs_shows_differing_params_and_metrics_side_by_side(
    store: tuple[Telemetry, Path],
) -> None:
    telemetry, root = store
    ids = []
    for name, weights, covered in (("base", "base", 9), ("checkpoint", "d" * 64, 11)):
        with telemetry.run(name, contract(dense_weights_sha256=weights)) as run:
            run.log_metrics(
                {"coverage_at_5.all.count": covered, "coverage_at_5.all.denominator": 16}
            )
            assert run.run_id is not None
            ids.append(run.run_id)

    table = compare_runs(f"sqlite:///{root / 'mlflow.db'}", ids, prefix="coverage_at_5")

    assert table["differing_params"] == {"dense_weights_sha256": ["base", "d" * 64]}
    assert table["metrics"]["coverage_at_5.all.count"] == [9.0, 11.0]
    assert table["metrics"]["coverage_at_5.all.denominator"] == [16.0, 16.0]


def test_every_run_carries_its_contract_manifest_config_and_validation(
    store: tuple[Telemetry, Path],
) -> None:
    telemetry, _ = store
    gates = {"dialogue_gate": {"verified_rate_min": 0.9, "passed": True}}

    with telemetry.run("dialogues", contract(retriever="bm25", top_k=5)) as run:
        run.add_data(vector_manifest_sha256="f" * 64, notes="free text is not a digest")
        report = run.record_validation(gates)

    client = telemetry.mlflow.MlflowClient()
    assert run.run_id is not None
    logged = client.get_run(run.run_id)
    tags = logged.data.tags
    assert tags["project"] == "huquqim"
    assert tags["evaluation.protocol"] == "dialogue-report-v1"
    assert tags["data.dialogues_sha256"] == "e" * 64
    assert tags["data.vector_manifest_sha256"] == "f" * 64
    assert "data.notes" not in tags
    assert tags["validation.status"] == "passed"
    assert tags["promotion.eligible"] == "false"
    assert "unreviewed_labels" in tags["promotion.blockers"]
    assert report["promotion_eligible"] is False
    files = {
        item.path
        for folder in ("lineage", "config", "evaluation")
        for item in client.list_artifacts(run.run_id, folder)
    }
    assert files == {
        "lineage/manifest.json",
        "config/resolved_config.json",
        "evaluation/validation_report.json",
    }
    manifest = telemetry.mlflow.artifacts.load_dict(f"runs:/{run.run_id}/lineage/manifest.json")
    assert manifest["status"] == "FINISHED"
    assert manifest["validation_status"] == "passed"
    assert manifest["data"]["vector_manifest_sha256"] == "f" * 64
    assert manifest["config_sha256"] == tags["config.sha256"]


def _comparison_run(
    telemetry: Telemetry,
    follow_ups: list[int],
    recall: list[int],
    *,
    run_contract: RunContract | None = None,
    include_items: bool = True,
    logged_recall: float | None = None,
) -> str:
    with telemetry.run("paired", run_contract or contract()) as run:
        run.log_metrics(
            {
                "verified_rate": sum(follow_ups) / len(follow_ups),
                "risk_recall": sum(recall) / len(recall)
                if logged_recall is None
                else logged_recall,
            }
        )
        if include_items:
            rows = {
                hashlib.sha256(str(i).encode()).hexdigest(): {
                    "verified_rate": [a, 1],
                    "risk_recall": [b, 1],
                }
                for i, (a, b) in enumerate(zip(follow_ups, recall, strict=True))
            }
            run.log_dict({"schema_version": 1, "items": rows}, COMPARISON_ITEMS_ARTIFACT)
    assert run.run_id is not None
    return run.run_id


def test_compare_to_baseline_uses_paired_intervals_and_persists_the_result(
    store: tuple[Telemetry, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    telemetry, root = store
    baseline = _comparison_run(telemetry, [1] * 6 + [0] * 6, [1] * 12)
    candidate = _comparison_run(telemetry, [1] * 8 + [0] * 4, [1] * 12)
    uri = f"sqlite:///{root / 'mlflow.db'}"
    main(
        [
            "compare-to-baseline",
            "--candidate",
            candidate,
            "--baseline",
            baseline,
            "--metrics",
            "verified_rate,risk_recall",
            "--mlflow-tracking-uri",
            uri,
        ]
    )
    result = json.loads(capsys.readouterr().out)
    metric = result["metrics"]["verified_rate"]
    assert metric["pairs"] == 12
    assert metric["difference"] == pytest.approx(2 / 12)
    assert metric["ci95"][0] == 0
    assert metric["verdict"] == "within_noise"
    assert result["verdict"] == "inconclusive"
    assert result == compare_to_baseline(uri, candidate, baseline, ["verified_rate", "risk_recall"])
    client = telemetry.mlflow.MlflowClient(tracking_uri=uri)
    tags = client.get_run(candidate).data.tags
    assert tags["baseline.run_id"] == baseline
    assert tags["baseline.verdict"] == "inconclusive"
    artifact = f"runs:/{candidate}/evaluation/baseline_comparison.json"
    assert telemetry.mlflow.artifacts.load_dict(artifact) == result


def test_risk_recall_floor_overrides_improvements_and_the_interval(
    store: tuple[Telemetry, Path],
) -> None:
    telemetry, root = store
    baseline = _comparison_run(telemetry, [0] * 12, [1] * 12)
    candidate = _comparison_run(telemetry, [1] * 12, [0] + [1] * 11)
    result = compare_to_baseline(
        f"sqlite:///{root / 'mlflow.db'}", candidate, baseline, ["verified_rate"]
    )
    assert result["metrics"]["verified_rate"]["verdict"] == "improved"
    assert result["metrics"]["risk_recall"]["ci95"][1] == 0
    assert result["metrics"]["risk_recall"]["verdict"] == "regressed"
    assert result["verdict"] == "worse"


def test_replacing_a_baseline_comparison_clears_stale_verdict_on_failure(
    store: tuple[Telemetry, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    telemetry, root = store
    baseline = _comparison_run(telemetry, [0] * 12, [1] * 12)
    candidate = _comparison_run(telemetry, [1] * 12, [1] * 12)
    uri = f"sqlite:///{root / 'mlflow.db'}"
    assert compare_to_baseline(uri, candidate, baseline, ["verified_rate"])["verdict"] == "better"

    def fail(*args: Any, **kwargs: Any) -> None:
        raise telemetry.mlflow.exceptions.MlflowException("simulated artifact write failure")

    monkeypatch.setattr(telemetry.mlflow.MlflowClient, "log_dict", fail)
    with pytest.raises(ValueError, match="MLflow comparison failed"):
        compare_to_baseline(uri, candidate, baseline, ["risk_recall"])
    tags = telemetry.mlflow.MlflowClient(tracking_uri=uri).get_run(candidate).data.tags
    assert "baseline.verdict" not in tags


@pytest.mark.parametrize(
    ("candidate_items", "baseline_items", "reason"),
    [
        (False, True, "candidate has no comparison_items.json"),
        (True, False, "baseline has no comparison_items.json"),
        (False, False, "candidate and baseline have no comparison_items.json"),
    ],
)
def test_legacy_runs_report_missing_paired_evidence(
    store: tuple[Telemetry, Path], candidate_items: bool, baseline_items: bool, reason: str
) -> None:
    telemetry, root = store
    baseline = _comparison_run(telemetry, [0] * 12, [1] * 12, include_items=baseline_items)
    candidate = _comparison_run(telemetry, [1] * 12, [1] * 12, include_items=candidate_items)
    client = telemetry.mlflow.MlflowClient()
    client.log_metric(baseline, "turn_p95_seconds", 2)
    client.log_metric(candidate, "turn_p95_seconds", 1)
    result = compare_to_baseline(
        f"sqlite:///{root / 'mlflow.db'}",
        candidate,
        baseline,
        ["verified_rate", "turn_p95_seconds"],
    )
    metric = result["metrics"]["verified_rate"]
    assert metric["difference"] == 1
    assert metric["ci95"] is None
    assert metric["verdict"] == "not_measured"
    assert metric["reason"] == reason
    assert result["metrics"]["turn_p95_seconds"]["verdict"] == "improved"
    assert result["verdict"] == "inconclusive"


def test_candidate_without_items_still_fails_the_headline_risk_gate(
    store: tuple[Telemetry, Path],
) -> None:
    telemetry, root = store
    baseline = _comparison_run(telemetry, [0], [1])
    candidate = _comparison_run(telemetry, [1], [0], include_items=False)
    result = compare_to_baseline(
        f"sqlite:///{root / 'mlflow.db'}", candidate, baseline, ["verified_rate"]
    )
    assert result["metrics"]["risk_recall"]["verdict"] == "regressed"
    assert result["verdict"] == "worse"


def test_new_candidate_uses_exact_risk_counts_against_a_legacy_baseline(
    store: tuple[Telemetry, Path],
) -> None:
    telemetry, root = store
    baseline = _comparison_run(telemetry, [0] * 12, [1] * 12, include_items=False)
    candidate = _comparison_run(telemetry, [1] * 12, [0] + [1] * 11, logged_recall=0.98)
    result = compare_to_baseline(
        f"sqlite:///{root / 'mlflow.db'}", candidate, baseline, ["risk_recall"]
    )
    assert result["metrics"]["risk_recall"]["candidate"] == pytest.approx(11 / 12)
    assert result["verdict"] == "worse"


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"split": "test"}, "split"),
        ({"protocol": "different"}, "evaluation.protocol"),
        (
            {"data": {"dialogues_sha256": "d" * 64}},
            "data.dialogues_sha256 differs: candidate dddddddd, baseline eeeeeeee",
        ),
        ({"data": {}}, "data.dialogues_sha256 differs: candidate missing, baseline eeeeeeee"),
        (
            {"data": {"dialogues_sha256": "e" * 64, "cases_sha256": "c" * 64}},
            "data.cases_sha256 differs: candidate cccccccc, baseline missing",
        ),
    ],
)
def test_baseline_rejects_mismatched_run_inputs(
    store: tuple[Telemetry, Path], change: dict[str, Any], field: str
) -> None:
    telemetry, root = store
    baseline = _comparison_run(telemetry, [0], [1])
    candidate = _comparison_run(telemetry, [1], [1], run_contract=replace(contract(), **change))
    uri = f"sqlite:///{root / 'mlflow.db'}"
    with pytest.raises(ValueError, match=field):
        compare_to_baseline(uri, candidate, baseline, ["verified_rate"])
    assert "baseline.verdict" not in telemetry.mlflow.MlflowClient().get_run(candidate).data.tags


def test_a_cli_dialogue_run_reads_well_in_the_ui_and_leaks_nothing(
    corpus: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("mlflow")
    from huquqim_ml import cli

    root = tmp_path / "store"
    root.mkdir()
    monkeypatch.chdir(root)
    dialogues = tmp_path / "dialogues-smoke.jsonl"
    dialogues.write_text(json.dumps(dialogue()) + "\n", encoding="utf-8")
    model = ScriptedModel([reply(follow_up=True), reply(follow_up=True)])
    monkeypatch.setattr(cli, "ChatClient", lambda *args, **kwargs: model)
    monkeypatch.setattr(cli, "llm_metadata", lambda *_: ("Q4_K_M", "gguf"))
    weights = tmp_path / "model.gguf"
    weights.write_bytes(b"synthetic weights")
    uri = f"sqlite:///{root / 'mlflow.db'}"

    main(
        ["evaluate-dialogues", str(corpus), str(dialogues), str(tmp_path / "out"), "--mlflow"]
        + ["--mlflow-tracking-uri", uri]
        + ["--hypothesis", "Depth 30 improves evidence coverage", "--llm-weights", str(weights)]
    )

    run_id = json.loads(capsys.readouterr().out)["mlflow_run_id"]
    import mlflow

    run = mlflow.MlflowClient(tracking_uri=uri).get_run(run_id)
    assert run.info.run_name == "dialogues-bm25-qwen3.5-9b-generate-v3.2"
    description = run.data.tags["mlflow.note.content"]
    assert description.startswith("**Hypothesis:** Depth 30 improves evidence coverage\n\n")
    assert run.data.tags["run.hypothesis"] == "Depth 30 improves evidence coverage"
    digest = hashlib.sha256(b"synthetic weights").hexdigest()
    assert run.data.tags["llm.weights_sha256"] == digest
    assert run.data.tags["llm.quantization"] == "Q4_K_M"
    assert run.data.tags["llm.format"] == "gguf"
    manifest = mlflow.artifacts.load_dict(f"runs:/{run_id}/lineage/manifest.json")
    assert manifest["hypothesis"] == "Depth 30 improves evidence coverage"
    assert manifest["llm"] == {"weights_sha256": digest, "quantization": "Q4_K_M", "format": "gguf"}
    items = mlflow.artifacts.load_dict(f"runs:/{run_id}/{COMPARISON_ITEMS_ARTIFACT}")["items"]
    assert list(items.values())[0]["verified_rate"] == [1, 2]
    assert "| Follow-up questions whose law quote verified | 1 / 2 (50%) | ≥ 90% |" in description
    assert run.data.tags["mlflow.source.name"] == "huquqim_ml.cli"
    assert run.data.metrics["verified_rate"] == 0.5
    assert run.data.metrics["gate_passed"] == 0.0
    assert run.data.metrics["progress.turns"] == 2
    assert run.inputs is not None
    (dataset,) = run.inputs.dataset_inputs
    assert dataset.dataset.name == "dialogues-smoke.jsonl"
    for path in root.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert CANARY.encode() not in data, path
            assert str(Path.home()).encode() + b"/Desktop" not in data or path.suffix == ".db"


def test_a_cli_retrieval_run_logs_case_counts_under_paired_ids(
    corpus: Path, store: tuple[Telemetry, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    telemetry, root = store
    rows = tmp_path / "cases.jsonl"
    row = {
        "id": "case-1",
        "locale": "uz_latn",
        "domain": "wages",
        "question": f"Ish haqi qachon to'lanadi {CANARY}?",
        "required_provisions": [WAGE],
        "expected_outcome": "answer",
        "reviewed_by": None,
    }
    rows.write_text(json.dumps(row) + "\n", encoding="utf-8")
    uri = f"sqlite:///{root / 'mlflow.db'}"
    main(
        [
            "evaluate",
            str(corpus),
            str(rows),
            str(tmp_path / "out"),
            "--retrieval-only",
            "--mlflow",
            "--mlflow-tracking-uri",
            uri,
            "--hypothesis",
            "Lexical retrieval finds the wage rule",
        ]
    )
    run_id = json.loads(capsys.readouterr().out)["mlflow_run_id"]
    run = telemetry.mlflow.MlflowClient(tracking_uri=uri).get_run(run_id)
    assert run.data.tags["run.hypothesis"] == "Lexical retrieval finds the wage rule"
    assert "llm.weights_sha256" not in run.data.tags
    artifact = telemetry.mlflow.artifacts.load_dict(f"runs:/{run_id}/{COMPARISON_ITEMS_ARTIFACT}")
    assert list(artifact["items"]) == [hashlib.sha256(b"case-1").hexdigest()]
    assert list(artifact["items"].values())[0]["coverage_at_5"] == [1, 1]
    assert CANARY not in json.dumps(artifact)


def test_sealed_test_dialogues_need_an_explicit_flag_and_dev_runs_skip_them(
    corpus: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from huquqim_ml import cli

    dialogues = tmp_path / "dialogues.jsonl"
    rows = [dialogue(), dialogue(id="dlg-sealed", split="test")]
    dialogues.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    monkeypatch.setattr(
        cli, "ChatClient", lambda *args, **kwargs: ScriptedModel([reply(), reply()])
    )
    base = ["evaluate-dialogues", str(corpus), str(dialogues)]

    with pytest.raises(SystemExit):
        main([*base, str(tmp_path / "a"), "--split", "test"])
    assert "sealed" in capsys.readouterr().err

    main([*base, str(tmp_path / "b")])
    report = json.loads(capsys.readouterr().out)
    assert report["summary"]["dialogues"] == 1
    assert report["lineage"]["split"] == "dev"

    main([*base, str(tmp_path / "c"), "--split", "test", "--use-sealed-test"])
    assert json.loads(capsys.readouterr().out)["lineage"]["split"] == "test"


def test_validation_is_fail_closed() -> None:
    passed = {"passed": True}

    assert validation_report({"a": passed}, ())["status"] == "passed"
    assert validation_report({"a": passed}, ())["promotion_eligible"] is True
    assert validation_report({"a": passed, "b": {"passed": False}}, ())["status"] == "rejected"
    pending = validation_report({"a": passed, "audit": {"passed": None}}, ())
    assert pending["status"] == "incomplete"
    assert pending["promotion_blockers"] == ["validation_incomplete"]
    assert validation_report(None, ())["status"] == "no_gates"
    blocked = validation_report({"a": passed}, ("dirty_tree",))
    assert blocked["promotion_eligible"] is False


def test_contract_identity_and_blockers() -> None:
    clean = {"commit": "a" * 40, "dirty": False}
    base = RunContract(
        run_type="evaluation",
        source=clean,
        config={"retriever": "dense", "top_k": 20},
        data={"cases_sha256": "b" * 64, "cases_file": "has spaces.jsonl"},
        split="dev",
        labels="reviewed",
        environment={"lockfile_sha256": "c" * 64},
        hypothesis="Dense retrieval increases coverage",
        dvc_versions={"cases": "d" * 32},
    )

    assert replace(base, dvc_versions=None).blockers == ("missing_data_version",)
    assert base.tags()["data.cases.dvc_md5"] == "d" * 32
    assert base.manifest()["dvc_versions"]["cases"] == "d" * 32
    assert base.blockers == ()
    assert base.tags()["run.class"] == "candidate"
    assert "data.cases_file" not in base.tags()
    same = RunContract(**{**base.__dict__, "config": {"top_k": 20, "retriever": "dense"}})
    assert same.identity == base.identity
    other = RunContract(**{**base.__dict__, "config": {"retriever": "dense", "top_k": 5}})
    assert other.identity != base.identity
    dirty = RunContract(**{**base.__dict__, "source": {"commit": None, "dirty": True}})
    assert dirty.blockers == ("unknown_commit", "dirty_tree")
    assert RunContract(**{**base.__dict__, "labels": "mixed"}).blockers == ("unreviewed_labels",)
    assert replace(base, hypothesis=None).blockers == ("missing_hypothesis",)
    llm = replace(base, llm={"weights_sha256": "unknown"})
    assert llm.blockers == ("unknown_llm_weights",)
    known = replace(llm, llm={"weights_sha256": "b" * 64})
    assert known.blockers == ()
    assert known.identity != replace(known, llm={"weights_sha256": "c" * 64}).identity
    assert known.identity != replace(known, hypothesis="A different hypothesis").identity


@pytest.mark.parametrize("hypothesis", ["a\nb", "a\rb", "a\u2028b", "x" * 301, " "])
@pytest.mark.parametrize("command", ["evaluate", "evaluate-dialogues"])
def test_hypothesis_rejects_invalid_input(command: str, hypothesis: str) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main([command, "corpus", "input", "output", "--hypothesis", hypothesis])
    assert exit_info.value.code == 2


def test_hashing_weight_directories_uses_relative_paths_and_contents(tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    for directory, filenames in ((first, ("a", "b")), (second, ("b", "a"))):
        directory.mkdir()
        for filename in filenames:
            (directory / filename).write_text(filename)
    assert weights_sha256(first) == weights_sha256(second)
    (second / "a").rename(second / "renamed")
    assert weights_sha256(first) != weights_sha256(second)
    (first / "a").write_text("changed")
    assert weights_sha256(first) != weights_sha256(second)
    with pytest.raises(ValueError, match="weights"):
        weights_sha256(tmp_path / "missing")


def test_llm_metadata_reads_native_lm_studio_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    requests: list[str] = []

    def get(url: str, **kwargs: Any) -> httpx.Response:
        requests.append(url)
        assert kwargs["headers"]["Authorization"] == "Bearer synthetic"
        return httpx.Response(
            200,
            json={
                "models": [
                    {
                        "type": "llm",
                        "key": "catalog/model",
                        "loaded_instances": [{"id": "loaded-model"}],
                        "quantization": {"name": "Q4_K_M"},
                        "format": "gguf",
                    }
                ]
            },
            request=httpx.Request("GET", url),
        )

    monkeypatch.setenv("LM_API_TOKEN", "synthetic")
    monkeypatch.setattr(httpx, "get", get)
    assert llm_metadata("http://localhost:1234/v1", "loaded-model", "lmstudio") == (
        "Q4_K_M",
        "gguf",
    )
    assert llm_metadata("http://localhost:1234/v1", "unknown-model", "lmstudio") == (
        "unknown",
        "unknown",
    )
    assert llm_metadata("http://localhost:1234/v1", "loaded-model", "generic") == (
        "unknown",
        "unknown",
    )
    assert requests == ["http://localhost:1234/api/v1/models"] * 2


def test_llm_metadata_unavailable_is_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(url: str, **kwargs: Any) -> httpx.Response:
        raise httpx.ConnectError("offline", request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", unavailable)
    assert llm_metadata("http://localhost:1234/v1", "model", "lmstudio") == ("unknown", "unknown")


def test_mlflow_flag_picks_the_comparison_experiment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from huquqim_ml import cli

    seen: list[str | None] = []

    def start(cls: type[Telemetry], name: str | None, uri: str | None = None) -> Telemetry:
        seen.append(name)
        return cls()

    monkeypatch.setattr(cli, "Telemetry", Telemetry)
    monkeypatch.setattr(Telemetry, "start", classmethod(start))
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    args = ["evaluate", str(tmp_path), str(tmp_path / "c.jsonl"), str(tmp_path / "out")]

    with pytest.raises(SystemExit):
        main([*args, "--retrieval-only", "--mlflow"])
    with pytest.raises(SystemExit):
        main([*args, "--mlflow"])
    with pytest.raises(SystemExit):
        main(args)

    assert seen == [EXPERIMENTS["retrieval"], EXPERIMENTS["answer"], None]


def test_logging_the_sealed_test_split_needs_an_explicit_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    args = ["evaluate", str(tmp_path), str(tmp_path / "c.jsonl"), str(tmp_path / "out")]
    args += ["--split", "test", "--benchmark", str(tmp_path), "--mlflow-experiment", "x"]

    with pytest.raises(SystemExit):
        main(args)
    assert "the test split is sealed" in capsys.readouterr().err


# Fine-tuned checkpoints


def test_a_checkpoint_is_accepted_only_under_its_own_digest(tmp_path: Path) -> None:
    (tmp_path / "model.safetensors").write_bytes(b"tuned")

    with pytest.raises(ValueError, match="model.safetensors SHA-256 mismatch"):
        BgeEncoder(tmp_path, weights_sha256=hashlib.sha256(b"other").hexdigest())
    with pytest.raises(FileNotFoundError):
        BgeEncoder(tmp_path)  # the base model still requires its pinned pickle


def test_checkpoint_vectors_carry_the_checkpoint_identity() -> None:
    digest = hashlib.sha256(b"tuned").hexdigest()

    assert bge_configuration()["weight_sha256"] == BGE_WEIGHTS_SHA256
    assert bge_configuration(digest)["weight_sha256"] == digest


def test_tracking_uri_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    from huquqim_ml.tracking.runs import DEFAULT_TRACKING_URI, resolve_tracking_uri

    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    assert resolve_tracking_uri() == DEFAULT_TRACKING_URI
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5001")
    assert resolve_tracking_uri() == "http://localhost:5001"
    assert resolve_tracking_uri("sqlite:///custom.db") == "sqlite:///custom.db"


def test_late_data_change_is_recorded_in_tags_and_manifest(store: tuple[Telemetry, Path]) -> None:
    telemetry, root = store
    run_contract = replace(
        contract(),
        source={"commit": "a" * 40, "dirty": False},
        labels="reviewed",
        hypothesis="Verify lineage",
        dvc_versions={"corpus": "b" * 32},
    )
    with telemetry.run("lineage-check", run_contract) as run:
        validation = run.record_validation(
            {"quality": {"passed": True}}, extra_blockers=("data_changed_during_run",)
        )
        assert validation["promotion_eligible"] is False
    assert run.run_id
    client = telemetry.mlflow.MlflowClient(tracking_uri=f"sqlite:///{root / 'mlflow.db'}")
    tags = client.get_run(run.run_id).data.tags
    assert tags["run.class"] == "research"
    assert tags["promotion.blockers"] == "data_changed_during_run"
    manifest = telemetry.mlflow.artifacts.load_dict(f"runs:/{run.run_id}/lineage/manifest.json")
    assert manifest["promotion_blockers"] == ["data_changed_during_run"]
