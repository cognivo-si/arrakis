from pathlib import Path

import pytest

from huquqim_ml.cli import main
from tests.factories import tree, write_export


def test_cli_prepare_rebuild_and_verify(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    raw_html = write_export(tmp_path / "export")
    first, second = tmp_path / "first", tmp_path / "second"

    main(["prepare", "--source", str(tmp_path / "export"), "--raw-html", str(raw_html), str(first)])
    main(["rebuild", str(first), str(second)])
    main(["verify", str(second)])

    assert tree(first) == tree(second)
    assert '"slice": "wages"' in capsys.readouterr().out


def test_cli_reports_errors_without_a_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["verify", str(tmp_path / "missing")])
    assert exit_info.value.code == 1
    assert capsys.readouterr().err.startswith("error:")
