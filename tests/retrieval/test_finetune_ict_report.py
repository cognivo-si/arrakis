import json
import sys
from importlib import metadata
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace

import pytest

from experiments import finetune_ict
from huquqim_ml.common.io import json_lines, sha256_hex


def test_ict_main_writes_report_for_repeated_exclusion_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    text = (
        "Mehnat shartnomasidagi shartlar ikki tarafning kelishuviga binoan belgilanadi. "
        "Har bir taraf kelishilgan hujjatni belgilangan muddatda topshirishi kerak."
    )
    ids = ["fixture-a", "fixture-b"]
    (corpus / "provisions.jsonl").write_bytes(
        json_lines({"provision_version_id": pid, "source_text": text} for pid in ids)
    )
    (corpus / "search.jsonl").write_bytes(
        json_lines({"provision_version_id": pid, "search_text": text} for pid in ids)
    )
    (corpus / "manifest.json").write_bytes(b"{}")
    benchmark = Path("tests/fixtures/core_benchmark")
    draft_rows = Path("experiments/questions/question-drafts-v1.jsonl").read_bytes().splitlines()
    exclusions = [tmp_path / "exclusion one.jsonl", tmp_path / "exclusion two.jsonl"]
    for path, row in zip(exclusions, draft_rows[:2], strict=True):
        path.write_bytes(row + b"\n")
    question_pairs = tmp_path / "question pairs.jsonl"
    question_pairs.write_bytes(
        json_lines(
            {"id": pid, "question": "Shartnomani kimga topshiraman?", "provision_version_id": pid}
            for pid in ids
        )
    )
    output = tmp_path / "run"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "finetune_ict",
            str(corpus),
            str(benchmark),
            str(output),
            "--device",
            "cpu",
            "--exclude-cases",
            str(exclusions[0]),
            "--exclude-cases",
            str(exclusions[1]),
            "--question-pairs",
            str(question_pairs),
        ],
    )

    class FakeEncoder:
        def corpus(self, rows: list[tuple[str, str]]) -> tuple[list[str], None]:
            return [pid for pid, _ in rows], None

        def rankings(self, ids: list[str], corpus: None, questions: list[str]) -> list[list[str]]:
            return [ids for _ in questions]

    model = object()
    modules = {
        "torch": SimpleNamespace(
            manual_seed=lambda seed: None,
            __version__="test-torch",
            version=SimpleNamespace(cuda=None),
        ),
        "sentence_transformers": SimpleNamespace(SentenceTransformer=lambda *args, **kwargs: model),
    }
    monkeypatch.setattr(finetune_ict, "import_module", modules.__getitem__)
    monkeypatch.setattr(finetune_ict, "_Encoder", lambda *args, **kwargs: FakeEncoder())
    monkeypatch.setattr(finetune_ict, "train", lambda *args, **kwargs: [0.75])
    monkeypatch.setattr(metadata, "version", lambda name: "test-package")

    finetune_ict.main()

    report = json.loads((output / "report.json").read_bytes())
    assert report["config"]["exclude_cases"] == [str(path) for path in exclusions]
    assert report["config"]["question_pairs"] == str(question_pairs)
    assert report["config"]["epochs"] == 2
    assert report["config"]["save_model"] is False
    assert report["inputs"]["question_pairs_sha256"] == sha256_hex(question_pairs.read_bytes())
    assert [entry["sha256"] for entry in report["data"]["exclude_cases"]] == [
        sha256_hex(path.read_bytes()) for path in exclusions
    ]
    assert report["data"]["question_pairs"] == {
        "pairs": 2,
        "dropped_evaluation_article": 1,
        "kept": 1,
    }
    assert report["train_loss_by_epoch"] == [0.75]
    assert report["after"]["dev_summary"] == report["before"]["dev_summary"]
    assert report["after"]["dev_summary"]["answerable"] > 0
    assert json.loads(capsys.readouterr().out) == {
        "before": report["before"],
        "after": report["after"],
    }


def test_report_encoder_handles_windows_paths_nested_with_other_values() -> None:
    path = PureWindowsPath(r"C:\lab\exclusion one.jsonl")
    values = {"config": {"inputs": [0, path, {"options": [False, None, path]}]}}
    encoded = json.dumps(values, default=finetune_ict._json_default)
    assert json.loads(encoded) == {
        "config": {"inputs": [0, str(path), {"options": [False, None, str(path)]}]}
    }
