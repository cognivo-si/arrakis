"""Bounded Prometheus metrics for the private ML service."""

from typing import Any, get_args

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from huquqim_ml.contracts import load_schema
from huquqim_ml.generate.verify import DropReason, FollowUpDropReason, Verification

_CLAIM_REASONS = frozenset(get_args(DropReason))
_FOLLOWUP_REASONS = frozenset(get_args(FollowUpDropReason))
_RISKS = frozenset(load_schema("generate")["definitions"]["RiskFlag"]["enum"])


class ServiceMetrics:
    def __init__(self, setup_version: str, verifier_version: str) -> None:
        self.registry = CollectorRegistry()
        self.setup_version = setup_version
        self.verifier_version = verifier_version
        labels = ("setup_version",)
        self.requests = Counter(
            "huquqim_requests_total",
            "Completed requests",
            ("endpoint", "status", *labels),
            registry=self.registry,
        )
        self.seconds = Histogram(
            "huquqim_request_seconds",
            "Request duration",
            ("endpoint", *labels),
            registry=self.registry,
            buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, float("inf")),
        )
        self.outcomes = Counter(
            "huquqim_generate_outcome_total",
            "Verified outcomes",
            ("outcome", *labels),
            registry=self.registry,
        )
        self.claims = Counter(
            "huquqim_claims_total",
            "Claim verification results",
            ("result", *labels),
            registry=self.registry,
        )
        self.followups = Counter(
            "huquqim_followup_dropped_total",
            "Dropped follow-ups",
            ("reason", *labels),
            registry=self.registry,
        )
        self.risks = Counter(
            "huquqim_risk_flags_total", "Risk flags", ("flag", *labels), registry=self.registry
        )
        self.candidates = Histogram(
            "huquqim_retrieval_candidates", "Retrieved candidates", labels, registry=self.registry
        )
        self.info = Gauge(
            "huquqim_setup_info",
            "Active setup and versions",
            ("setup_version", "prompt_version", "verifier_version"),
            registry=self.registry,
        )

        self.info.labels(setup_version, "unknown", verifier_version).set(1)

    def observe(self, endpoint: str, status: int, seconds: float, result: Any) -> None:
        version = self.setup_version
        status_label = (
            str(status) if status in {200, 401, 409, 413, 422, 499, 500, 503} else "other"
        )
        self.requests.labels(endpoint, status_label, version).inc()
        self.seconds.labels(endpoint, version).observe(seconds)
        if result is None:
            return
        if result.candidate_count is not None:
            self.candidates.labels(version).observe(result.candidate_count)
        verified: Verification | None = result.verification
        if verified is None:
            return
        outcome = (
            "abstain" if verified.abstained and verified.outcome == "limited" else verified.outcome
        )
        self.outcomes.labels(outcome, version).inc()
        self.claims.labels("kept", version).inc(len(verified.claims))
        for reason, count in verified.dropped.items():
            if reason in _CLAIM_REASONS:
                self.claims.labels(reason, version).inc(count)
        if verified.follow_up_dropped in _FOLLOWUP_REASONS:
            self.followups.labels(verified.follow_up_dropped, version).inc()
        for flag in verified.risk_flags:
            if flag in _RISKS:
                self.risks.labels(flag, version).inc()
        if result.prompt_version in {"generate-v2.1", "generate-v3.2", "generate-v4.2"}:
            self.info.labels(version, result.prompt_version, self.verifier_version).set(1)

    def render(self) -> bytes:
        return bytes(generate_latest(self.registry))
