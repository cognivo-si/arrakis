"""Optional MLflow telemetry for offline RAG traces, evaluation runs and fine-tuning runs.

Off unless a caller passes an experiment name. MLflow is imported only then, from the
``tracking`` extra. Telemetry never decides behavior: if MLflow is missing, the store is
unreachable, or a logging call fails, a warning is logged once, telemetry turns itself
off, and the evaluation continues with the same results.

Privacy. Every exported field goes through one allowlist (``TRACE_FIELDS``). Span
attributes and trace tags are identifiers, enums, counts and timings only: a string
value must be a single token of ``[A-Za-z0-9_.:/@+-]``, so free text (questions,
history, facts, prompts, model output) cannot pass even under an allowed key. Spans
carry no inputs or outputs, exceptions are recorded as a type name only, and MLflow's
automatic ``mlflow.user`` and git remote metadata are replaced. Run parameters are
configuration, with credential-like keys dropped and URL credentials stripped.

Tracking contract. Every run is opened from a ``RunContract``: run type, code revision
and dirty state, data digests, split, label review state, evaluation protocol, seed, the
resolved configuration (logged as parameters and as ``config/resolved_config.json``) and
the environment (Python, platform, ``uv.lock`` digest, key package versions). The run
gets searchable tags for all of these, a ``run.identity`` fingerprint of code + data +
configuration + environment, and a ``lineage/manifest.json`` artifact. Gates from the
evaluation report become ``evaluation/validation_report.json`` and a fail-closed
``validation.status``; ``promotion.eligible`` is true only for a clean commit, reviewed
labels, required run metadata and passed gates. MLflow records evidence; it never promotes
or deploys anything.
"""

import hashlib
import json
import logging
import os
import platform
import re
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from html import escape
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import ModuleType
from typing import Any
from urllib.parse import urlsplit, urlunsplit

LOGGER = logging.getLogger(__name__)

DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"
SERVICE_USER = "huquqim-eval"
PROJECT = "huquqim"
TRACKING_SCHEMA_VERSION = "1"

# One experiment per comparison boundary (``project/area/task``). Retriever, checkpoint,
# model, prompt version and split are run parameters and tags, never experiment names.
EXPERIMENTS = {
    "retrieval": f"{PROJECT}/retrieval/benchmark",
    "answer": f"{PROJECT}/answer/benchmark",
    "dialogues": f"{PROJECT}/interview/dialogues",
    "training": f"{PROJECT}/retrieval/ict-finetune",
}
_PACKAGES = ("mlflow", "torch", "transformers", "numpy")

# Allowed span-attribute and trace-tag keys, with the value kinds each may hold.
TRACE_FIELDS: dict[str, tuple[str, ...]] = {
    # identity and configuration
    "dialogue_id": ("token",),
    "turn": ("int",),
    "corpus_manifest_sha256": ("token",),
    "release_id": ("token",),
    "retriever": ("token",),
    "analyzer": ("token",),
    "top_k": ("int",),
    "journey_scope": ("token",),
    "dense_weights_sha256": ("token",),
    "model": ("token",),
    "model_revision": ("token",),
    "prompt_version": ("token",),
    "questions_left": ("int",),
    "plan_mode": ("bool",),
    # retrieval
    "candidate_count": ("int",),
    "ranked_provision_ids": ("tokens",),
    "expected_retrieved": ("bool",),
    # generation
    "seconds": ("float",),
    "first_token_seconds": ("float",),
    "prompt_tokens": ("int",),
    "completion_tokens": ("int",),
    "reply_usable": ("bool",),
    "claims_proposed": ("int",),
    "proposed_provision_ids": ("tokens",),
    "follow_up_proposed": ("bool",),
    "plan_steps_proposed": ("int",),
    "excerpted_provision_ids": ("tokens",),
    # verification
    "outcome": ("token",),
    "invalid_reason": ("token",),
    "claims_kept": ("int",),
    "rejected": ("counts",),
    "cited_provision_ids": ("tokens",),
    "expected_cited": ("bool",),
    "follow_up_verified": ("bool",),
    "follow_up_rejected": ("token",),
    "risk_flags": ("tokens",),
    "condition_provision_id": ("token",),
    "plan_steps_kept": ("int",),
    "plan_rejected": ("counts",),
    # turn result
    "response_kind": ("token",),
    "failure_stage": ("token",),
    "error_type": ("token",),
}
_TOKEN = re.compile(r"[A-Za-z0-9_.:/@+-]{1,200}")
_SECRET_KEY = re.compile(r"token|secret|password|passwd|api[_-]?key|credential|auth", re.I)


def clean_fields(fields: Mapping[str, Any]) -> dict[str, Any]:
    """Keep only allowlisted keys whose values have the allowed kind; drop everything else."""
    cleaned: dict[str, Any] = {}
    for key, value in fields.items():
        kinds = TRACE_FIELDS.get(key)
        if kinds is None or value is None:
            continue
        kind = kinds[0]
        if kind == "token" and isinstance(value, str) and _TOKEN.fullmatch(value):
            cleaned[key] = value
        elif kind == "int" and isinstance(value, int) and not isinstance(value, bool):
            cleaned[key] = value
        elif kind == "float" and isinstance(value, (int, float)) and not isinstance(value, bool):
            cleaned[key] = float(value)
        elif kind == "bool" and isinstance(value, bool):
            cleaned[key] = value
        elif kind == "tokens" and isinstance(value, (list, tuple)):
            cleaned[key] = [v for v in value if isinstance(v, str) and _TOKEN.fullmatch(v)][:50]
        elif kind == "counts" and isinstance(value, Mapping):
            cleaned[key] = {
                k: v
                for k, v in value.items()
                if isinstance(k, str)
                and _TOKEN.fullmatch(k)
                and isinstance(v, int)
                and not isinstance(v, bool)
            }
    return cleaned


def clean_params(params: Mapping[str, Any], prefix: str = "") -> dict[str, str]:
    """Flatten configuration to ``a.b`` parameters; drop credential-like keys, strip URL users."""
    flat: dict[str, str] = {}
    for key, value in params.items():
        name = f"{prefix}{key}"
        if _SECRET_KEY.search(str(key)):
            continue
        if isinstance(value, Mapping):
            flat |= clean_params(value, f"{name}.")
        elif isinstance(value, (list, tuple)):
            flat[name] = ",".join(_strip_url(str(item)) for item in value)[:500]
        elif value is not None:
            flat[name] = _strip_url(str(value))[:500]
    return flat


def _strip_url(value: str) -> str:
    """Remove ``user:password@`` from a URL; leave anything else unchanged."""
    if "://" not in value:
        return value
    try:
        parts = urlsplit(value)
    except ValueError:
        return "redacted-url"
    if parts.username is None and parts.password is None:
        return value
    host = parts.hostname or ""
    netloc = f"{host}:{parts.port}" if parts.port else host
    return urlunsplit((parts.scheme, netloc, parts.path, "", ""))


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

    def record_validation(self, gates: Mapping[str, Any] | None) -> dict[str, Any]:
        """Turn report gates into a validation report; see ``validation_report``."""
        return validation_report(gates, ())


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

    def record_validation(self, gates: Mapping[str, Any] | None) -> dict[str, Any]:
        report = validation_report(gates, self.contract.blockers)
        self.validation = report
        self.log_dict(report, "evaluation/validation_report.json")
        self.set_tags(
            {
                "validation.status": report["status"],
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
        uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI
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
            handle.log_dict(manifest, "lineage/manifest.json")
            self.guard(lambda: self.mlflow.end_run(status=status))

    def progress(self, metrics: Mapping[str, float], step: int) -> None:
        """Live metrics for the active run, so a long run shows progress before it ends."""
        if self.enabled:
            numbers = {k: float(v) for k, v in metrics.items() if not isinstance(v, bool)}
            self.guard(lambda: self.mlflow.log_metrics(numbers, step=step))

    def flush(self) -> None:
        self.guard(lambda: self.mlflow.flush_trace_async_logging())


# MLflow fills these from the OS user, git remote and script path; none belongs here.
_SAFE_METADATA = {
    "mlflow.user": SERVICE_USER,
    "mlflow.source.git.repoURL": "redacted",
    "mlflow.source.name": "huquqim_ml.cli",  # not the local absolute path
}


def _drop_payloads(span: Any) -> None:
    """Span processor: no span leaves the process with inputs or outputs."""
    if span.inputs is not None:
        span.set_inputs(None)
    if span.outputs is not None:
        span.set_outputs(None)


# Tracking contract


def fingerprint(value: Any) -> str:
    """SHA-256 of canonical JSON."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def file_sha256(path: Path) -> str | None:
    """SHA-256 of a file's bytes, or None when it does not exist."""
    if not path.is_file():
        return None
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def weights_sha256(path: Path) -> str:
    """Hash a weights file or a nonempty tree of (relative filename, file digest) pairs."""

    def required_digest(file: Path) -> str:
        digest = file_sha256(file)
        if digest is None:
            raise ValueError("LLM weights must contain regular files")
        return digest

    if path.is_file():
        return required_digest(path)
    if not path.is_dir():
        raise ValueError("LLM weights path must be a file or a nonempty directory")

    def fail(error: OSError) -> None:
        raise error

    entries = []
    for directory, _, files in path.walk(on_error=fail):
        for name in files:
            file = directory / name
            entries.append((file.relative_to(path).as_posix(), required_digest(file)))
    if not entries:
        raise ValueError("LLM weights directory is empty")
    return fingerprint(sorted(entries))


def validate_hypothesis(text: str) -> str:
    if len(text) > 300 or text.splitlines() != [text] or not text.strip():
        raise ValueError("hypothesis must be one nonempty line of at most 300 characters")
    return text.strip()


def environment(repository: Path) -> dict[str, str | None]:
    """Interpreter, platform, ``uv.lock`` digest and key package versions; no host or user."""
    lockfile = next(
        (
            folder / "uv.lock"
            for folder in (repository, *repository.parents)
            if (folder / "uv.lock").is_file()
        ),
        None,
    )
    packages: dict[str, str | None] = {}
    for package in _PACKAGES:
        try:
            packages[f"package.{package}"] = version(package)
        except PackageNotFoundError:
            packages[f"package.{package}"] = None
    return {
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "lockfile_sha256": None if lockfile is None else file_sha256(lockfile),
    } | packages


def _digests(values: Mapping[str, Any]) -> dict[str, str]:
    """Data identities: single-token values only, so a path or text never becomes a tag."""
    return {
        key: value
        for key, value in values.items()
        if isinstance(value, str) and _TOKEN.fullmatch(value)
    }


@dataclass(frozen=True)
class RunContract:
    """What every tracked run must state about its code, data, configuration and environment."""

    run_type: str
    source: Mapping[str, Any]
    config: Mapping[str, Any]
    data: Mapping[str, str | None]
    split: str
    labels: str
    environment: Mapping[str, str | None]
    protocol: str | None = None
    seed: int | None = None
    hypothesis: str | None = None
    llm: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        if self.hypothesis is not None:
            object.__setattr__(self, "hypothesis", validate_hypothesis(self.hypothesis))

    @classmethod
    def create(
        cls,
        run_type: str,
        *,
        repository: Path,
        config: Mapping[str, Any],
        data: Mapping[str, str | None],
        split: str,
        labels: str,
        protocol: str | None = None,
        seed: int | None = None,
        hypothesis: str | None = None,
        llm: Mapping[str, str] | None = None,
    ) -> "RunContract":
        from huquqim_ml.evaluation.report import source_revision

        return cls(
            run_type=run_type,
            source=source_revision(repository),
            config=config,
            data=data,
            split=split,
            labels=labels,
            environment=environment(repository),
            protocol=protocol,
            seed=seed,
            hypothesis=hypothesis,
            llm=llm,
        )

    @property
    def resolved_config(self) -> dict[str, str]:
        return clean_params(self.config)

    @property
    def config_sha256(self) -> str:
        return fingerprint(self.resolved_config)

    @property
    def identity(self) -> str:
        """Same code, data, configuration and lockfile give the same identity."""
        return fingerprint(
            {
                "commit": self.source.get("commit"),
                "data": _digests(self.data),
                "config_sha256": self.config_sha256,
                "lockfile_sha256": self.environment.get("lockfile_sha256"),
                **({"hypothesis": self.hypothesis} if self.hypothesis is not None else {}),
                **({"llm": dict(self.llm)} if self.llm is not None else {}),
            }
        )

    @property
    def blockers(self) -> tuple[str, ...]:
        """Why this run's evidence cannot support a promotion, before its gates are read."""
        reasons = []
        if self.source.get("commit") is None:
            reasons.append("unknown_commit")
        if self.source.get("dirty") is not False:
            reasons.append("dirty_tree")
        if self.labels != "reviewed":
            reasons.append("unreviewed_labels")
        if not reasons:
            if self.hypothesis is None:
                reasons.append("missing_hypothesis")
            if self.llm is not None and not re.fullmatch(
                r"[0-9a-f]{64}", self.llm.get("weights_sha256", "")
            ):
                reasons.append("unknown_llm_weights")
        return tuple(reasons)

    def tags(self) -> dict[str, str]:
        tags = {
            "project": PROJECT,
            "run.type": self.run_type,
            "run.class": "research" if self.blockers else "candidate",
            "run.identity": self.identity,
            "tracking.schema_version": TRACKING_SCHEMA_VERSION,
            "code.commit": str(self.source.get("commit") or "unknown"),
            "code.dirty": str(self.source.get("dirty")).lower(),
            "config.sha256": self.config_sha256,
            "split": self.split,
            "labels": self.labels,
            "environment.python": str(self.environment.get("python")),
            "environment.lockfile_sha256": str(self.environment.get("lockfile_sha256")),
        }
        if self.protocol:
            tags["evaluation.protocol"] = self.protocol
        if self.seed is not None:
            tags["seed"] = str(self.seed)
        if self.hypothesis is not None:
            tags["run.hypothesis"] = self.hypothesis
        if self.llm is not None:
            tags.update({f"llm.{key}": value for key, value in self.llm.items()})
        return tags | {f"data.{key}": value for key, value in _digests(self.data).items()}

    def manifest(self, extra_data: Mapping[str, str] | None = None) -> dict[str, Any]:
        """The reproducibility manifest: everything needed to rebuild this run's inputs."""
        return {
            "tracking_schema_version": TRACKING_SCHEMA_VERSION,
            "project": PROJECT,
            "run_type": self.run_type,
            "run_identity": self.identity,
            "code": {"commit": self.source.get("commit"), "dirty": self.source.get("dirty")},
            "data": _digests(self.data) | dict(extra_data or {}),
            "split": self.split,
            "labels": self.labels,
            "evaluation_protocol": self.protocol,
            "seed": self.seed,
            "hypothesis": self.hypothesis,
            "llm": None if self.llm is None else dict(self.llm),
            "config_sha256": self.config_sha256,
            "environment": dict(self.environment),
            "promotion_blockers": list(self.blockers),
        }


def validation_report(gates: Mapping[str, Any] | None, blockers: Sequence[str]) -> dict[str, Any]:
    """Fail-closed gate summary: a gate passes only when it reports ``passed: true``.

    ``passed`` when every gate passed, ``rejected`` when any failed, ``incomplete`` when
    a gate has no verdict (no cases, or a pending lawyer audit), ``no_gates`` when the
    report has none. A run is promotion-eligible only when it passed and has no blockers.
    """
    checks = {
        name: gate.get("passed") if isinstance(gate, Mapping) else None
        for name, gate in sorted((gates or {}).items())
    }
    if not checks:
        status = "no_gates"
    elif any(value is False for value in checks.values()):
        status = "rejected"
    elif all(value is True for value in checks.values()):
        status = "passed"
    else:
        status = "incomplete"
    all_blockers = [*blockers] + ([] if status == "passed" else [f"validation_{status}"])
    return {
        "status": status,
        "checks": checks,
        "gates": json.loads(json.dumps(dict(gates or {}), default=str)),
        "promotion_eligible": not all_blockers,
        "promotion_blockers": all_blockers,
    }


# Training runs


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


# Evaluation runs


def coverage_metrics(
    results: Sequence[Any], cutoffs: Sequence[int] = (1, 5, 20)
) -> dict[str, float]:
    """Evidence coverage at each cutoff as count and denominator, overall and per slice.

    Slices: input language and journey (benchmark labels), and reviewed vs unreviewed
    labels. Reuses each case's ``covered_at``; only answerable cases count.
    """
    groups: dict[str, list[Any]] = {"all": []}
    for result in results:
        if not (result.evidence_groups or result.required_provisions):
            continue
        label = result.benchmark or {}
        keys = [
            "all",
            f"input_locale.{label.get('input_locale', 'unlabeled')}",
            f"journey.{label.get('journey', 'unlabeled')}",
            f"labels.{'reviewed' if result.reviewed else 'unreviewed'}",
        ]
        for key in keys:
            groups.setdefault(key, []).append(result)
    metrics: dict[str, float] = {}
    for key, members in sorted(groups.items()):
        for cutoff in cutoffs:
            scored = [r for r in members if cutoff in r.covered_at]
            covered = sum(r.covered_at[cutoff] for r in scored)
            metrics[f"coverage_at_{cutoff}.{key}.count"] = covered
            metrics[f"coverage_at_{cutoff}.{key}.denominator"] = len(scored)
    return metrics


def flatten_metrics(summary: Mapping[str, Any], prefix: str = "") -> dict[str, float]:
    """Numeric leaves of a report summary as ``a.b.c`` metrics; text and lists are skipped."""
    flat: dict[str, float] = {}
    for key, value in summary.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat |= flatten_metrics(value, f"{name}.")
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            flat[name] = float(value)
        elif isinstance(value, bool):
            flat[name] = float(value)
    return flat


def compare_runs(tracking_uri: str, run_ids: Sequence[str], prefix: str = "") -> dict[str, Any]:
    """Side-by-side params and metrics of several runs (metrics filtered by ``prefix``)."""
    module = import_module("mlflow")
    client = module.MlflowClient(tracking_uri=tracking_uri)
    runs = [client.get_run(run_id) for run_id in run_ids]
    metric_names = sorted(
        {name for run in runs for name in run.data.metrics if name.startswith(prefix)}
    )
    param_names = sorted({name for run in runs for name in run.data.params})
    differing = [
        name for name in param_names if len({run.data.params.get(name) for run in runs}) > 1
    ]
    return {
        "runs": [{"run_id": run.info.run_id, "name": run.info.run_name} for run in runs],
        "differing_params": {
            name: [run.data.params.get(name) for run in runs] for name in differing
        },
        "metrics": {name: [run.data.metrics.get(name) for run in runs] for name in metric_names},
    }
