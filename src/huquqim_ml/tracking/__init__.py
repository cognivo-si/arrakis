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

# Preserve the original module import surface for existing callers.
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

from huquqim_ml.common.git import (
    _PACKAGES as _PACKAGES,
)
from huquqim_ml.common.git import (
    environment,
    source_revision,
)
from huquqim_ml.tracking.compare import (
    compare_runs,
    coverage_metrics,
    flatten_metrics,
)
from huquqim_ml.tracking.contracts import (
    EXPERIMENTS,
    PROJECT,
    TRACKING_SCHEMA_VERSION,
    RunContract,
    validate_hypothesis,
)
from huquqim_ml.tracking.lineage import (
    _digests as _digests,
)
from huquqim_ml.tracking.lineage import (
    file_sha256,
    fingerprint,
    weights_sha256,
)
from huquqim_ml.tracking.runs import (
    DEFAULT_TRACKING_URI,
    LOGGER,
    Run,
    Stage,
    Telemetry,
    TrainingLog,
    training_run,
)
from huquqim_ml.tracking.runs import (
    _metric_key as _metric_key,
)
from huquqim_ml.tracking.runs import (
    _MlflowRun as _MlflowRun,
)
from huquqim_ml.tracking.runs import (
    _SpanStage as _SpanStage,
)
from huquqim_ml.tracking.security import (
    _SAFE_METADATA as _SAFE_METADATA,
)
from huquqim_ml.tracking.security import (
    _SECRET_KEY as _SECRET_KEY,
)
from huquqim_ml.tracking.security import (
    _TOKEN as _TOKEN,
)
from huquqim_ml.tracking.security import (
    SERVICE_USER,
    TRACE_FIELDS,
    clean_fields,
    clean_params,
)
from huquqim_ml.tracking.security import (
    _drop_payloads as _drop_payloads,
)
from huquqim_ml.tracking.security import (
    _strip_url as _strip_url,
)
from huquqim_ml.tracking.validation import (
    validation_report,
)

__all__ = [
    "Any",
    "Callable",
    "DEFAULT_TRACKING_URI",
    "EXPERIMENTS",
    "Iterator",
    "LOGGER",
    "Mapping",
    "ModuleType",
    "PROJECT",
    "PackageNotFoundError",
    "Path",
    "Run",
    "RunContract",
    "SERVICE_USER",
    "Sequence",
    "Stage",
    "TRACE_FIELDS",
    "TRACKING_SCHEMA_VERSION",
    "Telemetry",
    "TrainingLog",
    "clean_fields",
    "clean_params",
    "compare_runs",
    "contextmanager",
    "coverage_metrics",
    "dataclass",
    "environment",
    "escape",
    "field",
    "file_sha256",
    "fingerprint",
    "flatten_metrics",
    "hashlib",
    "import_module",
    "json",
    "logging",
    "os",
    "platform",
    "re",
    "source_revision",
    "time",
    "training_run",
    "urlsplit",
    "urlunsplit",
    "validate_hypothesis",
    "validation_report",
    "version",
    "weights_sha256",
]
