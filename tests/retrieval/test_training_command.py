"""Verify the training launcher without starting a training run."""

import json
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import pytest

from experiments import run_ict_training


@pytest.mark.parametrize("dry", [True, False])
def test_launcher_records_revision_and_selects_expected_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dry: bool
) -> None:
    corpus = tmp_path / run_ict_training.CORPUS
    corpus.mkdir(parents=True)
    (corpus / "manifest.json").write_text("{}")
    commands: list[list[str]] = []
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: "a" * 40 + "\n")

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        if "stdout" in kwargs:
            with tarfile.open(fileobj=kwargs["stdout"], mode="w"):
                pass
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", run)
    arguments = ["train", "--data-root", str(tmp_path), "--device", "cpu"]
    if dry:
        arguments.append("--dry-run")
    monkeypatch.setattr(sys, "argv", arguments)
    run_ict_training.main()

    output = next((tmp_path / "training-runs").iterdir())
    source = json.loads((output / "source.json").read_text())
    assert source["git_commit"] == "a" * 40
    assert source["dry_run"] == dry
    assert "--dry-run" in commands[1] if dry else "--save-model" in commands[1]
    assert ("torch==2.9.1" in commands[1]) is not dry
