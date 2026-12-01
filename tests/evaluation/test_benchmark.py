import json
import warnings
from pathlib import Path
from typing import Any

import pytest

from huquqim_ml.cli import main
from huquqim_ml.common.io import json_lines
from huquqim_ml.corpus import prepare_corpus
from huquqim_ml.evaluation import CaseResult, EvaluationRun, load_cases, write_report
from huquqim_ml.evaluation.benchmark import verify_benchmark
from huquqim_ml.evaluation.cases import EvidenceArticleWarning
from tests.factories import article, snapshot

WAGE = "lexuz:-6257288:uz_latn:0:153"
LEAVE = "lexuz:-6257288:uz_latn:0:154"
ALTERNATIVE = "lexuz:-6257288:uz_latn:0:155"
PADDING = " Faqat sinov uchun yetarli uzunlikdagi sintetik matn."


def row(case_id: str, split: str, groups: list[list[str]]) -> dict[str, Any]:
    return {
        "id": case_id,
        "question": "ish haqi",
        "locale": "uz_latn",
        "domain": "wages",
        "evidence_groups": groups,
        "expected_outcome": "answer",
        "reviewed_by": None,
        "benchmark": {
            "family_id": case_id,
            "split": split,
            "input_locale": "ru" if split == "test" else "uz_latn",
            "journey": "wages",
        },
    }


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    directory = tmp_path / "corpus"
    prepare_corpus(
        snapshot(
            article(10, "153", text="Ish haqi to'lanadi." + PADDING),
            article(11, "154", text="Mehnat ta'tili beriladi." + PADDING),
            article(12, "155", text="Muqobil to'lov qoidasi." + PADDING),
        ),
        directory,
    )
    return directory


def test_frozen_benchmark_keeps_cases_fixed_across_retrieval_runs(
    corpus: Path, tmp_path: Path
) -> None:
    path = tmp_path / "cases.jsonl"
    # Only WAGE matches. That satisfies the first group, but not the second.
    dev = row("single-group", "dev", [[WAGE, ALTERNATIVE]])
    test = row("two-groups", "test", [[WAGE, ALTERNATIVE], [LEAVE]])
    test["question"] = "где указан ish haqi"
    path.write_bytes(json_lines([dev, test]))
    manifest = tmp_path / "frozen"
    main(["freeze-benchmark", str(corpus), str(path), str(manifest)])
    with pytest.raises(SystemExit, match="1"):
        main(["evaluate", str(corpus), str(path), str(tmp_path / "mixed"), "--retrieval-only"])

    def run(split: str, analyzer: str, name: str) -> dict[str, Any]:
        output = tmp_path / name
        main(
            [
                "evaluate",
                str(corpus),
                str(path),
                str(output),
                "--retrieval-only",
                "--benchmark",
                str(manifest),
                "--split",
                split,
                "--analyzer",
                analyzer,
            ]
        )
        report: dict[str, Any] = json.loads((output / "report.json").read_bytes())
        sample = json.loads((output / "cases.jsonl").read_bytes())
        assert sample["id"] == (test if split == "test" else dev)["id"]
        assert sample["retrieved"] == [WAGE]
        return report

    exact = run("test", "exact", "exact")
    alternate = run("test", "prefix5", "prefix")
    dev_report = run("dev", "exact", "dev")
    assert dev_report["summary"]["retrieval"]["coverage@5"] == {"value": 1.0, "n": 1}
    assert exact["summary"]["retrieval"]["coverage@5"] == {"value": 0.0, "n": 1}
    assert exact["benchmark"]["by_input_locale"]["ru"]["cases"] == 1
    assert exact["benchmark"]["by_answer_locale"]["uz_latn"]["cases"] == 1
    assert exact["benchmark"]["by_journey"]["purchase"]["coverage@5"] == {"value": None, "n": 0}
    assert exact["benchmark"]["failures"] is None
    assert exact["benchmark"]["recommendation"]["decision"] == "hold"
    for key in ("cases_sha256", "corpus_manifest_sha256"):
        assert exact["lineage"][key] == alternate["lineage"][key]
    assert exact["lineage"]["benchmark"]["retrieval_revision"] == "bm25-v2-exact-query-v4"
    assert alternate["lineage"]["benchmark"]["retrieval_revision"] == "bm25-v2-prefix5-query-v4"

    other_corpus = tmp_path / "other-corpus"
    prepare_corpus(snapshot(), other_corpus)
    with pytest.raises(SystemExit, match="1"):
        main(
            [
                "evaluate",
                str(other_corpus),
                str(path),
                str(tmp_path / "wrong-corpus"),
                "--retrieval-only",
                "--benchmark",
                str(manifest),
                "--split",
                "test",
            ]
        )
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(SystemExit, match="1"):
        run("test", "exact", "changed")


def test_freeze_rejects_a_family_in_both_splits(
    corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = row("original", "dev", [[WAGE]])
    second = row("translation", "test", [[WAGE]])
    second["benchmark"]["family_id"] = first["benchmark"]["family_id"]
    path = tmp_path / "cases.jsonl"
    path.write_bytes(json_lines([first, second]))
    output = tmp_path / "frozen"
    with pytest.raises(SystemExit, match="1"):
        main(["freeze-benchmark", str(corpus), str(path), str(output)])
    assert "appears in both dev and test" in capsys.readouterr().err
    assert not output.exists()


def test_core_fixture_matches_its_manifest_and_does_not_cite_evidence() -> None:
    fixture = Path(__file__).parents[1] / "fixtures" / "core_benchmark"
    with warnings.catch_warnings():
        warnings.simplefilter("error", EvidenceArticleWarning)
        cases, digest = load_cases(fixture / "cases.jsonl")
    verify_benchmark(fixture, cases, digest)
    assert all(case["reviewed_by"] is None for case in cases)


def test_report_counts_unsafe_answers_and_unnecessary_abstentions(tmp_path: Path) -> None:
    unsafe = CaseResult("unsafe", "professional_help", False, [], [], {}, outcome="answer")
    missed = CaseResult("missed", "answer", False, [WAGE], [], {}, outcome="limited")
    report = write_report(
        tmp_path / "report", EvaluationRun([unsafe, missed], "fixture"), {}, benchmark_split="test"
    )
    assert report["benchmark"]["failures"] == {
        "unsafe_answer": 1,
        "unnecessary_abstention": 1,
        "missed_referral": 0,
        "unnecessary_referral": 0,
        "model_error": 0,
    }
