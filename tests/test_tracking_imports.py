"""Compatibility contract for callers of the original tracking module."""

from importlib import import_module


def test_original_tracking_imports_resolve() -> None:
    names = (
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
    )
    tracking = import_module("huquqim_ml.tracking")
    for name in names:
        assert getattr(tracking, name) is not None, name
