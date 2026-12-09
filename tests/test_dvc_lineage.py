"""Check DVC version extraction without touching an actual data store."""

import json
import subprocess
from pathlib import Path

import pytest

from huquqim_ml.tracking.dvc import dvc_version


def test_pointer_requires_clean_dvc_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = tmp_path / "corpus"
    dataset.mkdir()
    pointer = tmp_path / "corpus.dvc"
    pointer.write_text("outs:\n- md5: 0123456789abcdef0123456789abcdef.dir\n  path: corpus\n")
    response = subprocess.CompletedProcess([], 0, stdout="{}", stderr="")
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: response)
    assert dvc_version(dataset) == "0123456789abcdef0123456789abcdef.dir"
    response.stdout = json.dumps({"corpus.dvc": {"changed outs": {"modified": "corpus"}}})
    assert dvc_version(dataset) is None

    def git_failure(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.CalledProcessError(1, "git")

    monkeypatch.setattr(subprocess, "run", git_failure)
    assert dvc_version(dataset) is None
    pointer.write_text("outs:\n- md5: invalid\n  path: corpus\n")
    assert dvc_version(dataset) is None


def test_changed_snapshot_blocks_promotion(monkeypatch: pytest.MonkeyPatch) -> None:
    from huquqim_ml import cli
    from huquqim_ml.tracking.contracts import RunContract
    from huquqim_ml.tracking.runs import Run

    digest = "a" * 32
    contract = RunContract(
        run_type="evaluation",
        source={"commit": "b" * 40, "dirty": False},
        config={},
        data={"corpus_sha256": "c" * 64},
        split="test",
        labels="reviewed",
        environment={},
        hypothesis="Synthetic test",
        dvc_versions={"corpus": digest},
    )
    monkeypatch.setattr(cli, "data_versions", lambda _: {"corpus": None})
    blockers = cli._data_changed(contract, {"corpus": Path("/synthetic")})
    assert blockers == ("data_changed_during_run",)
    result = Run().record_validation({"quality": {"passed": True}}, extra_blockers=blockers)
    assert result["status"] == "passed"
    assert result["promotion_eligible"] is False
    assert result["promotion_blockers"] == ["data_changed_during_run"]
    monkeypatch.setattr(cli, "data_versions", lambda _: {"corpus": digest})
    assert cli._data_changed(contract, {"corpus": Path("/synthetic")}) == ()
