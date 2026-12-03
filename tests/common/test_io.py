from pathlib import Path

import pytest

from huquqim_ml.cli import main
from huquqim_ml.common.io import write_new_directory


def test_a_new_directory_gets_missing_parents(tmp_path: Path) -> None:
    output = tmp_path / "vectors" / "broad-bge-m3"

    write_new_directory(output, {"a.txt": b"x"})

    assert (output / "a.txt").read_bytes() == b"x"
    with pytest.raises(FileExistsError):
        write_new_directory(output, {"a.txt": b"y"})


def test_build_vectors_refuses_an_existing_output_before_loading_the_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "out").mkdir()

    with pytest.raises(SystemExit):
        main(["build-vectors", str(tmp_path), str(tmp_path / "out"), "--dense", "missing"])

    assert "output already exists" in capsys.readouterr().err


def test_an_empty_corpus_path_names_the_likely_cause(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        main(["evaluate-dialogues", "", str(tmp_path / "d.jsonl"), str(tmp_path / "out")])

    assert "is the corpus path variable" in capsys.readouterr().err
