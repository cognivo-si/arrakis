"""Allowlisted trace fields, sanitized parameters and MLflow metadata."""

import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit, urlunsplit

SERVICE_USER = "huquqim-eval"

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
