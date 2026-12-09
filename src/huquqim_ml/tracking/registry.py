"""Register evaluated answer pipelines and manage their approved MLflow aliases."""

import json
import os
import re
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Any

from huquqim_ml.common.io import json_line, sha256_hex

MODEL_NAME = "huquqim-answer-setup"


def _eligible(run: Any) -> None:
    tags = run.data.tags
    blockers = []
    if run.info.status != "FINISHED":
        blockers.append("unfinished_run")
    if tags.get("split") != "test":
        blockers.append("requires_test_split")
    if tags.get("promotion.eligible") != "true":
        blockers.append(tags.get("promotion.blockers") or "ineligible")
    if tags.get("validation.status") != "passed":
        blockers.append(f"validation_{tags.get('validation.status', 'missing')}")
    if blockers:
        raise ValueError("registration blocked: " + ", ".join(blockers))


def _required(data: dict[str, Any], key: str) -> Any:
    value = data.get(key)
    if not value:
        raise ValueError(f"missing setup evidence: {key}")
    return value


def _approval(value: str, field: str) -> str:
    if not value.strip() or len(value) > 300 or value.splitlines() != [value]:
        raise ValueError(f"{field} must be a nonempty single line of at most 300 characters")
    return value.strip()


class SetupRegistry:
    def __init__(self, uri: str) -> None:
        try:
            self.mlflow = import_module("mlflow")
        except ImportError as error:
            raise ValueError("setup registry requires the tracking extra") from error
        self.uri = uri
        self.client = self.mlflow.MlflowClient(tracking_uri=uri, registry_uri=uri)

    def _artifact(self, run_id: str, path: str) -> dict[str, Any]:
        with TemporaryDirectory() as directory:
            local = self.client.download_artifacts(run_id, path, directory)
            data = json.loads(Path(local).read_bytes())
        if not isinstance(data, dict):
            raise ValueError(f"invalid run artifact: {path}")
        return data

    def _setup(self, run: Any) -> dict[str, Any]:
        run_id = run.info.run_id
        manifest = self._artifact(run_id, "lineage/manifest.json")
        report = self._artifact(run_id, "evaluation/report.json")
        validation = self._artifact(run_id, "evaluation/validation_report.json")
        if validation.get("status") != "passed" or validation.get("promotion_eligible") is not True:
            raise ValueError("validation artifact does not support promotion")
        lineage = _required(report, "lineage")
        data = _required(manifest, "data")
        identity = _required(manifest, "run_identity")
        if (
            identity != run.data.tags.get("run.identity")
            or manifest.get("split") != "test"
            or _required(data, "corpus_manifest_sha256") != lineage.get("corpus_manifest_sha256")
        ):
            raise ValueError("inconsistent run identity, split or corpus digest")
        llm = _required(manifest, "llm")
        if not re.fullmatch(r"[0-9a-f]{64}", str(llm.get("weights_sha256", ""))):
            raise ValueError("missing verified LLM weights")
        retrieval = _required(lineage, "retrieval")
        _required(retrieval, "method")
        _required(retrieval, "retrieval_revision")
        return {
            "schema_version": 1,
            "dvc_versions": _required(manifest, "dvc_versions"),
            "source_run_id": run_id,
            "run_identity": identity,
            "code": _required(manifest, "code"),
            "data": data,
            "release_id": _required(lineage, "release_id"),
            "llm": {**llm, "id": _required(lineage, "model")},
            "prompt_version": _required(lineage, "prompt_version"),
            "verifier_version": _required(lineage, "verifier_version"),
            "retrieval": retrieval,
            "reranker": retrieval.get("rerank"),
            "glossary_version": retrieval.get("query_expansion"),
        }

    def register(self, run_id: str) -> dict[str, Any]:
        run = self.client.get_run(run_id)
        _eligible(run)
        setup = self._setup(run)
        content = json_line(setup)
        digest = sha256_hex(content)
        tags = {
            "run.identity": setup["run_identity"],
            "run.hypothesis": _required(run.data.tags, "run.hypothesis"),
            "baseline.verdict": run.data.tags.get("baseline.verdict", "pending"),
            "setup.sha256": digest,
            **{f"data.{k}": v for k, v in setup["data"].items()},
            **{f"data.{k}.dvc_md5": v for k, v in setup["dvc_versions"].items()},
        }
        try:
            self.client.create_registered_model(MODEL_NAME)
        except self.mlflow.exceptions.MlflowException as error:
            if error.error_code != "RESOURCE_ALREADY_EXISTS":
                raise
        versions = self.client.search_model_versions(
            f"name = '{MODEL_NAME}' AND tags.`setup.sha256` = '{digest}'"
        )
        if versions:
            version = versions[0]
        else:
            model = self.client.create_logged_model(
                run.info.experiment_id,
                name=MODEL_NAME,
                source_run_id=run_id,
                model_type="answer-pipeline",
                tags=tags,
            )
            try:
                with TemporaryDirectory() as directory:
                    path = Path(directory) / "setup.json"
                    path.write_bytes(content)
                    self.client.log_model_artifact(model.model_id, str(path))
                self.client.finalize_logged_model(model.model_id, "READY")
            except Exception:
                self.client.finalize_logged_model(model.model_id, "FAILED")
                raise
            version = self.client.create_model_version(
                MODEL_NAME,
                model.artifact_location,
                run_id=run_id,
                model_id=model.model_id,
                tags=tags,
            )
        # A retry can resume an interrupted registration. Replaying an older receipt
        # must not displace a subsequently selected challenger.
        if not version.tags.get("registration.complete"):
            self.client.set_registered_model_alias(MODEL_NAME, "challenger", version.version)
            self.client.set_model_version_tag(
                MODEL_NAME, version.version, "registration.complete", "true"
            )
        return {"version": str(version.version), "source_run_id": run_id, "setup_sha256": digest}

    def champion_run_id(self) -> str:
        champion = self.client.get_model_version_by_alias(MODEL_NAME, "champion")
        return str(champion.run_id)

    def _read_version(self, version: Any) -> dict[str, Any]:
        with TemporaryDirectory() as directory:
            path = self.mlflow.artifacts.download_artifacts(
                artifact_uri=version.source.rstrip("/") + "/setup.json",
                dst_path=directory,
                tracking_uri=self.uri,
            )
            content = Path(path).read_bytes()
        digest = sha256_hex(content)
        setup = json.loads(content)
        if digest != version.tags.get("setup.sha256") or setup["source_run_id"] != version.run_id:
            raise ValueError("registered setup digest or source run mismatch")
        return {
            "version": str(version.version),
            "source_run_id": version.run_id,
            "setup_sha256": digest,
            "setup": setup,
        }

    def show_champion(self) -> dict[str, Any]:
        return self._read_version(self.client.get_model_version_by_alias(MODEL_NAME, "champion"))

    def promote(self, version: str, approved_by: str, accept_inconclusive: bool) -> dict[str, Any]:
        approver = _approval(approved_by, "approved-by")
        aliases = self.client.get_registered_model(MODEL_NAME).aliases
        previous = aliases.get("champion")
        candidate = self.client.get_model_version(MODEL_NAME, version)
        result = self._read_version(candidate)
        if str(previous) == version:
            if str(aliases.get("challenger")) == version:
                self.client.delete_registered_model_alias(MODEL_NAME, "challenger")
            return result
        if str(aliases.get("challenger")) != version:
            raise ValueError("version must be the current challenger")
        run = self.client.get_run(candidate.run_id)
        _eligible(run)
        verdict = run.data.tags.get("baseline.verdict")
        if verdict != "better" and not (accept_inconclusive and verdict == "inconclusive"):
            raise ValueError(f"promotion blocked by baseline.verdict={verdict or 'missing'}")
        if previous and run.data.tags.get("baseline.run_id") != self.champion_run_id():
            raise ValueError("compare the challenger against the current champion before promotion")
        from huquqim_ml.tracking.release import validate_release

        validation = self._artifact(candidate.run_id, "evaluation/validation_report.json")
        setup = result["setup"]
        release = {
            "schema_version": 1,
            "version": version,
            "setup": setup,
            "setup_sha256": result["setup_sha256"],
            "source_run_id": candidate.run_id,
            "run_identity": setup["run_identity"],
            "commit": setup["code"]["commit"],
            "data": setup["data"],
            "dvc_versions": setup["dvc_versions"],
            "validation": validation,
            "split": "test",
            "baseline_verdict": verdict,
            "approved_by": approver,
        }
        validate_release(release, version)
        output = Path("releases") / f"setup-{version}.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        content = json_line(release)
        with NamedTemporaryFile(dir=output.parent) as temporary:
            temporary.write(content)
            temporary.flush()
            os.fsync(temporary.fileno())
            try:
                os.link(temporary.name, output)
            except FileExistsError:
                if output.read_bytes() != content:
                    raise ValueError("existing release record differs") from None
        for key, value in {
            "previous_champion": str(previous or "none"),
            "approved_by": approver,
            "approved_at": datetime.now(UTC).isoformat(),
            "baseline.verdict": verdict,
        }.items():
            self.client.set_model_version_tag(MODEL_NAME, version, key, value)
        self.client.set_registered_model_alias(MODEL_NAME, "champion", version)
        self.client.delete_registered_model_alias(MODEL_NAME, "challenger")
        return result

    def rollback(self, approved_by: str, reason: str) -> dict[str, Any]:
        approver = _approval(approved_by, "approved-by")
        reason = _approval(reason, "reason")
        current = self.client.get_model_version_by_alias(MODEL_NAME, "champion")
        previous = current.tags.get("previous_champion")
        if not previous or previous == "none" or previous == str(current.version):
            raise ValueError("champion has no previous champion to restore")
        result = self._read_version(self.client.get_model_version(MODEL_NAME, previous))
        for key, value in {
            "rollback.approved_by": approver,
            "rollback.reason": reason,
            "rollback.at": datetime.now(UTC).isoformat(),
            "rollback.to": previous,
        }.items():
            self.client.set_model_version_tag(MODEL_NAME, current.version, key, value)
        self.client.set_registered_model_alias(MODEL_NAME, "champion", previous)
        return result
