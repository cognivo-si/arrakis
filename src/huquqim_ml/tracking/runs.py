"""Optional MLflow run lifecycle, tracing and training telemetry."""

import json
import logging
import os
import re
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from html import escape
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

from huquqim_ml.tracking.contracts import PROJECT, RunContract
from huquqim_ml.tracking.lineage import _digests, file_sha256
from huquqim_ml.tracking.security import (
    _SAFE_METADATA,
    _TOKEN,
    SERVICE_USER,
    _drop_payloads,
    clean_fields,
    clean_params,
)
from huquqim_ml.tracking.validation import validation_report

LOGGER = logging.getLogger("huquqim_ml.tracking")
DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"


def resolve_tracking_uri(explicit: str | None = None) -> str:
    return explicit or os.environ.get("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI


class Stage:
    """A timed span for one stage of a turn; ``record`` sets allowlisted attributes."""

    def record(self, **fields: Any) -> None:
        return None


class _SpanStage(Stage):
    def __init__(self, telemetry: "Telemetry", span: Any) -> None:
        self._telemetry, self._span = telemetry, span

    def record(self, **fields: Any) -> None:
        cleaned = clean_fields(fields)
        if cleaned:
            self._telemetry.guard(lambda: self._span.set_attributes(cleaned))


class Run:
    """An MLflow run handle; every method is a no-op when telemetry is off."""

    run_id: str | None = None

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        return None

    def log_params(self, params: Mapping[str, Any]) -> None:
        return None

    def set_tags(self, tags: Mapping[str, str]) -> None:
        return None

    def log_artifact(self, path: Path, artifact_path: str | None = None) -> None:
        return None

    def log_dict(self, data: Mapping[str, Any], artifact_file: str) -> None:
        return None

    def add_data(self, **digests: str | None) -> None:
        """Record a data digest that is known only after the run started."""
        return None

    def describe(self, markdown: str) -> None:
        """Set the run description shown on the run page (ours only, never user text)."""
        return None

    def log_dataset(self, name: str, digest: str, context: str) -> None:
        """Name a dataset by file name and digest, for the runs table's Dataset column."""
        return None

    def record_validation(
        self, gates: Mapping[str, Any] | None, *, extra_blockers: Sequence[str] = ()
    ) -> dict[str, Any]:
        """Turn report gates into a validation report; see ``validation_report``."""
        return validation_report(gates, extra_blockers)


class _MlflowRun(Run):
    def __init__(self, telemetry: "Telemetry", run_id: str, contract: "RunContract") -> None:
        self._telemetry, self.run_id, self.contract = telemetry, run_id, contract
        self.extra_data: dict[str, str] = {}
        self.validation: dict[str, Any] | None = None

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        numbers = {
            _metric_key(k): float(v)
            for k, v in metrics.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
        if numbers:
            self._telemetry.guard(lambda: self._telemetry.mlflow.log_metrics(numbers, step=step))

    def log_params(self, params: Mapping[str, Any]) -> None:
        cleaned = clean_params(params)
        if cleaned:
            self._telemetry.guard(lambda: self._telemetry.mlflow.log_params(cleaned))

    def set_tags(self, tags: Mapping[str, str]) -> None:
        cleaned = clean_params(tags)
        if cleaned:
            self._telemetry.guard(lambda: self._telemetry.mlflow.set_tags(cleaned))

    def log_artifact(self, path: Path, artifact_path: str | None = None) -> None:
        self._telemetry.guard(
            lambda: self._telemetry.mlflow.log_artifact(str(path), artifact_path=artifact_path)
        )

    def log_dict(self, data: Mapping[str, Any], artifact_file: str) -> None:
        self._telemetry.guard(lambda: self._telemetry.mlflow.log_dict(dict(data), artifact_file))

    def add_data(self, **digests: str | None) -> None:
        known = _digests(digests)
        self.extra_data |= known
        self.set_tags({f"data.{key}": value for key, value in known.items()})

    def describe(self, markdown: str) -> None:
        if self.contract.hypothesis is not None:
            hypothesis = escape(self.contract.hypothesis).replace("[", r"\[")
            markdown = f"**Hypothesis:** {hypothesis}\n\n{markdown}"
        text = markdown[:5000]
        self._telemetry.guard(lambda: self._telemetry.mlflow.set_tag("mlflow.note.content", text))

    def log_dataset(self, name: str, digest: str, context: str) -> None:
        if not (_TOKEN.fullmatch(name) and _TOKEN.fullmatch(digest)):
            return
        mlflow = self._telemetry.mlflow

        def log() -> None:
            from mlflow.data.code_dataset_source import CodeDatasetSource
            from mlflow.data.meta_dataset import MetaDataset

            source = CodeDatasetSource({"project": PROJECT, "file": name})
            dataset = MetaDataset(source, name=name, digest=digest[:16])  # type: ignore[abstract]
            mlflow.log_input(dataset, context=context)

        self._telemetry.guard(log)

    def record_validation(
        self, gates: Mapping[str, Any] | None, *, extra_blockers: Sequence[str] = ()
    ) -> dict[str, Any]:
        report = validation_report(gates, (*self.contract.blockers, *extra_blockers))
        self.validation = report
        self.log_dict(report, "evaluation/validation_report.json")
        self.set_tags(
            {
                "validation.status": report["status"],
                **({"run.class": "research"} if extra_blockers else {}),
                "promotion.eligible": str(report["promotion_eligible"]).lower(),
                "promotion.blockers": ",".join(report["promotion_blockers"]) or "none",
            }
        )
        return report


def _metric_key(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9_./ :-]", "_", key)[:250]


@dataclass
class Telemetry:
    """MLflow telemetry for one process; ``Telemetry()`` is off and does nothing."""

    experiment: str | None = None
    tracking_uri: str | None = None
    mlflow: Any = field(default=None, repr=False)
    _warned: bool = field(default=False, repr=False)

    @classmethod
    def start(cls, experiment: str | None, tracking_uri: str | None = None) -> "Telemetry":
        """Connect when ``experiment`` is set; on any failure, warn and return telemetry off."""
        if not experiment:
            return cls()
        uri = resolve_tracking_uri(tracking_uri)
        telemetry = cls(experiment, uri)
        if uri.startswith(("http://", "https://")):
            # Fail fast instead of retrying for minutes when the server is down.
            os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
            os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        try:
            module = import_module("mlflow")
            module.set_tracking_uri(uri)
            module.set_experiment(experiment)
            module.tracing.configure(span_processors=[_drop_payloads])
        except Exception as error:  # noqa: BLE001 - telemetry must never stop the caller
            telemetry._disable(error)
            return telemetry
        telemetry.mlflow = module
        return telemetry

    @property
    def enabled(self) -> bool:
        return self.mlflow is not None

    def guard(self, action: Callable[[], Any]) -> Any:
        """Run one MLflow call; on failure, warn once and turn telemetry off."""
        if not self.enabled:
            return None
        try:
            return action()
        except Exception as error:  # noqa: BLE001 - telemetry must never stop the caller
            self._disable(error)
            return None

    def _disable(self, error: BaseException) -> None:
        self.mlflow = None
        if not self._warned:
            self._warned = True
            LOGGER.warning(
                "MLflow telemetry is off for this process (%s); results are unaffected",
                type(error).__name__,
            )

    @contextmanager
    def turn(self, dialogue_id: str, turn: int, **fields: Any) -> Iterator[Stage]:
        """One trace per dialogue turn, linked to the others by ``dialogue_id`` as session."""
        with self._span("dialogue_turn", "CHAIN") as root:
            if isinstance(root, _SpanStage):
                tags = clean_fields({"dialogue_id": dialogue_id, "turn": turn} | fields)
                self.guard(
                    lambda: self.mlflow.update_current_trace(
                        session_id=dialogue_id if _TOKEN.fullmatch(dialogue_id) else None,
                        user=SERVICE_USER,
                        tags={k: str(v) for k, v in tags.items() if not isinstance(v, list)},
                        metadata=_SAFE_METADATA,
                        request_preview=f"{tags.get('dialogue_id', 'dialogue')} turn {turn}",
                        response_preview="",
                    )
                )
                root.record(dialogue_id=dialogue_id, turn=turn, **fields)
            yield root

    @contextmanager
    def stage(self, name: str, span_type: str) -> Iterator[Stage]:
        """A timed child span of the current turn."""
        with self._span(name, span_type) as span:
            yield span

    @contextmanager
    def _span(self, name: str, span_type: str) -> Iterator[Stage]:
        if not self.enabled:
            yield Stage()
            return
        manager = self.guard(lambda: self.mlflow.start_span(name=name, span_type=span_type))
        span = self.guard(manager.__enter__) if manager is not None else None
        if span is None:
            yield Stage()
            return
        try:
            yield _SpanStage(self, span)
        except BaseException as error:
            # Record only the exception type; never let MLflow capture its message.
            error_type = type(error).__name__
            self.guard(lambda: span.set_attributes({"error_type": error_type}))
            self.guard(lambda: span.set_status("ERROR"))
            self.guard(lambda: manager.__exit__(None, None, None))
            raise
        self.guard(lambda: manager.__exit__(None, None, None))

    @contextmanager
    def run(self, name: str, contract: "RunContract") -> Iterator[Run]:
        """One MLflow run per baseline or candidate configuration, opened from its contract."""
        if not self.enabled:
            yield Run()
            return
        safe_tags = {**_SAFE_METADATA, **contract.tags()}
        active = self.guard(lambda: self.mlflow.start_run(run_name=name, tags=safe_tags))
        if active is None:
            yield Run()
            return
        handle = _MlflowRun(self, active.info.run_id, contract)
        handle.log_params(contract.config)
        handle.log_dict(contract.resolved_config, "config/resolved_config.json")
        if contract.hypothesis is not None:
            handle.describe("")
        status = "FINISHED"
        try:
            yield handle
        except BaseException:
            status = "FAILED"
            raise
        finally:
            manifest = contract.manifest(handle.extra_data) | {"status": status}
            if handle.validation is not None:
                manifest["validation_status"] = handle.validation["status"]
                manifest["promotion_blockers"] = handle.validation["promotion_blockers"]
            handle.log_dict(manifest, "lineage/manifest.json")
            self.guard(lambda: self.mlflow.end_run(status=status))

    def progress(self, metrics: Mapping[str, float], step: int) -> None:
        """Live metrics for the active run, so a long run shows progress before it ends."""
        if self.enabled:
            numbers = {k: float(v) for k, v in metrics.items() if not isinstance(v, bool)}
            self.guard(lambda: self.mlflow.log_metrics(numbers, step=step))

    def flush(self) -> None:
        self.guard(lambda: self.mlflow.flush_trace_async_logging())


@contextmanager
def training_run(
    telemetry: Telemetry,
    name: str,
    *,
    repository: Path,
    hyperparameters: Mapping[str, Any],
    data: Mapping[str, Any],
    base_model: Mapping[str, Any],
    seed: int,
    split: str = "dev",
    reviewed_labels: bool = False,
    output: Path | None = None,
    hypothesis: str | None = None,
) -> Iterator["TrainingLog"]:
    """An MLflow run for one fine-tuning configuration, with lineage recorded up front.

    ``data`` holds dataset and corpus digests; ``base_model`` the model name, revision
    and weight digest. Log loss with ``TrainingLog.loss`` and the result with
    ``TrainingLog.checkpoint``. With ``output``, the lineage manifest is also written to
    ``output/manifest.json``, so an expensive run keeps its lineage when MLflow is down.
    """
    contract = RunContract.create(
        "training",
        repository=repository,
        config={
            "seed": seed,
            "split": split,
            "hyperparameters": dict(hyperparameters),
            "data": dict(data),
            "base_model": dict(base_model),
        },
        data=data,
        split=split,
        labels="reviewed" if reviewed_labels else "unreviewed",
        seed=seed,
        hypothesis=hypothesis,
    )
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        (output / "manifest.json").write_text(
            json.dumps(contract.manifest(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    started = time.perf_counter()
    with telemetry.run(name, contract) as run:
        log = TrainingLog(run, started)
        yield log
        run.log_metrics({"train.elapsed_seconds": round(time.perf_counter() - started, 1)})


@dataclass
class TrainingLog:
    run: Run
    started: float

    def loss(self, step: int, value: float, *, epoch: int | None = None) -> None:
        metrics = {"train.loss": value}
        if epoch is not None:
            metrics["train.epoch"] = epoch
        self.run.log_metrics(metrics, step=step)

    def gpu(self, torch: ModuleType | Any, step: int | None = None) -> None:
        """Log CUDA memory (and utilization if NVML is present); nothing without CUDA."""
        cuda = getattr(torch, "cuda", None)
        if cuda is None or not cuda.is_available():
            return
        metrics = {
            "gpu.memory_allocated_gib": cuda.memory_allocated() / 2**30,
            "gpu.max_memory_allocated_gib": cuda.max_memory_allocated() / 2**30,
        }
        try:
            metrics["gpu.utilization_percent"] = float(cuda.utilization())
        except Exception:  # noqa: BLE001 - NVML is optional
            pass
        self.run.log_metrics(metrics, step=step)

    def checkpoint(self, directory: Path) -> str | None:
        """Record the saved checkpoint's identity: the SHA-256 of its weights file."""
        for name in ("model.safetensors", "pytorch_model.bin"):
            digest = file_sha256(directory / name)
            if digest is not None:
                self.run.set_tags({"checkpoint.weights_sha256": digest, "checkpoint.file": name})
                return digest
        return None
