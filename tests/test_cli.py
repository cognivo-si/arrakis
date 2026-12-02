import json
from pathlib import Path

import pytest

from huquqim_ml.cli import main
from tests.factories import tree, write_export


def test_cli_prepare_rebuild_and_verify(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    raw_html = write_export(tmp_path / "export")
    first, second = tmp_path / "first", tmp_path / "second"

    main(["prepare", "--source", str(tmp_path / "export"), "--raw-root", str(raw_html), str(first)])
    main(["rebuild", str(first), str(second)])
    main(["verify", str(second)])

    assert tree(first) == tree(second)
    assert '"slice": "wages"' in capsys.readouterr().out


def test_cli_search_prints_ranked_hits(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    corpus = tmp_path / "corpus"
    main(
        [
            "prepare",
            "--source",
            str(tmp_path / "export"),
            "--raw-root",
            str(write_export(tmp_path / "export")),
            str(corpus),
        ]
    )
    capsys.readouterr()

    main(["search", str(corpus), "Mehnatga haq toʻlash", "--top-k", "1", "--journey", "wages"])

    result = json.loads(capsys.readouterr().out)
    assert len(result["corpus_manifest_sha256"]) == 64
    assert [hit["rank"] for hit in result["hits"]] == [1]


def test_cli_reports_errors_without_a_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["verify", str(tmp_path / "missing")])
    assert exit_info.value.code == 1
    assert capsys.readouterr().err.startswith("error:")


def test_cli_ask_without_matching_provisions_skips_the_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus = tmp_path / "corpus"
    raw_html = write_export(tmp_path / "export")
    main(
        ["prepare", "--source", str(tmp_path / "export"), "--raw-root", str(raw_html), str(corpus)]
    )
    capsys.readouterr()

    # The base URL is unreachable: the command must answer without calling it.
    main(["ask", str(corpus), "avtomobil kafolati", "--base-url", "http://127.0.0.1:9/v1"])

    result = json.loads(capsys.readouterr().out)
    assert result == {"outcome": "limited", "reason": "no matching provisions", "hits": []}


def test_cli_ask_reports_an_unreachable_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus = tmp_path / "corpus"
    raw_html = write_export(tmp_path / "export")
    main(
        ["prepare", "--source", str(tmp_path / "export"), "--raw-root", str(raw_html), str(corpus)]
    )
    capsys.readouterr()

    with pytest.raises(SystemExit) as exit_info:
        main(
            [
                "ask",
                str(corpus),
                "Mehnatga haq",
                "--base-url",
                "http://127.0.0.1:9/v1",
                "--timeout",
                "2",
            ]
        )
    assert exit_info.value.code == 1
    assert capsys.readouterr().err.startswith("error:")


def test_cli_search_accepts_an_analyzer(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    corpus = tmp_path / "corpus"
    raw_html = write_export(tmp_path / "export")
    main(
        ["prepare", "--source", str(tmp_path / "export"), "--raw-root", str(raw_html), str(corpus)]
    )
    capsys.readouterr()

    main(["search", str(corpus), "Mehnatga haqini", "--analyzer", "suffix"])

    assert json.loads(capsys.readouterr().out)["hits"]
    with pytest.raises(SystemExit):
        main(["search", str(corpus), "x", "--analyzer", "porter"])
