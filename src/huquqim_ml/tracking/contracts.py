"""Experiment names and the reproducibility contract for a tracked run."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from huquqim_ml.common.git import environment, source_revision
from huquqim_ml.tracking.lineage import _digests, fingerprint
from huquqim_ml.tracking.security import clean_params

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


def validate_hypothesis(text: str) -> str:
    if len(text) > 300 or text.splitlines() != [text] or not text.strip():
        raise ValueError("hypothesis must be one nonempty line of at most 300 characters")
    return text.strip()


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
    dvc_versions: Mapping[str, str | None] | None = None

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
        dvc_versions: Mapping[str, str | None] | None = None,
    ) -> "RunContract":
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
            dvc_versions=dvc_versions,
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
                "dvc_versions": _digests(self.dvc_versions or {}),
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
        if not self.dvc_versions or any(
            not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{32}(?:\.dir)?", value)
            for value in self.dvc_versions.values()
        ):
            reasons.append("missing_data_version")
        if not any(
            reason in reasons for reason in ("unknown_commit", "dirty_tree", "unreviewed_labels")
        ):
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
        return (
            tags
            | {f"data.{key}": value for key, value in _digests(self.data).items()}
            | {
                f"data.{key}.dvc_md5": value
                for key, value in _digests(self.dvc_versions or {}).items()
            }
        )

    def manifest(self, extra_data: Mapping[str, str] | None = None) -> dict[str, Any]:
        """The reproducibility manifest: everything needed to rebuild this run's inputs."""
        return {
            "tracking_schema_version": TRACKING_SCHEMA_VERSION,
            "project": PROJECT,
            "run_type": self.run_type,
            "run_identity": self.identity,
            "code": {"commit": self.source.get("commit"), "dirty": self.source.get("dirty")},
            "data": _digests(self.data) | dict(extra_data or {}),
            "dvc_versions": _digests(self.dvc_versions or {}),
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
