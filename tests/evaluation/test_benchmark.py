import json
import warnings
from pathlib import Path
from typing import Any

import pytest

from huquqim_ml.cli import main
from huquqim_ml.common.io import json_lines, sha256_hex
from huquqim_ml.corpus import prepare_corpus
from huquqim_ml.evaluation import CaseResult, EvaluationRun, load_cases, write_report
from huquqim_ml.evaluation.benchmark import verify_benchmark
from huquqim_ml.evaluation.cases import EvidenceArticleWarning
from huquqim_ml.retrieval.dense import BGE_SPEC
from tests.factories import DOCUMENT, article, snapshot
from tests.retrieval.test_dense import FakeEncoder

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
    assert exact["lineage"]["benchmark"]["retrieval_revision"] == "release-bm25-v2-exact-query-v4"
    assert (
        alternate["lineage"]["benchmark"]["retrieval_revision"]
        == "release-bm25-v2-prefix5-query-v4"
    )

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


def test_evaluate_cli_uses_core_cases_to_compare_predicted_and_oracle_journeys(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Use the checked-in core labels with a synthetic corpus so CI needs no external data.
    evidence_texts = {
        -6257288: {
            "253": "Maoshimni qachon berishlari kerak?",
            "254": (
                "Do‘kondan telefon oldim. Uyga kelib yoqsam, ishlamadi. Sotuvchi telefonni sotgan."
            ),
        },
        -4704: {"13": "Telefon uchun qoida.", "14": "Mahsulot uchun ta'mirlash qoidasi."},
    }
    documents = [
        {
            "scope": {"document_id": doc_id, "chapter": None},
            "document": DOCUMENT | {"id": doc_id, "url": f"https://lex.uz/uz/docs/{doc_id}"},
            "retrieved_at": "2026-11-21T23:05:56Z",
            "articles": [
                article(seq, number, lex_uz_doc=doc_id, text=text + PADDING)
                for seq, (number, text) in enumerate(rows.items(), 1)
            ],
        }
        for doc_id, rows in evidence_texts.items()
    ]
    corpus = tmp_path / "core-fixture"
    prepare_corpus(
        {
            "schema_version": "2",
            "corpus": {"name": "core", "language": "uz_latn"},
            "documents": documents,
        },
        corpus,
    )
    cases = Path(__file__).parents[1] / "fixtures" / "core_benchmark" / "cases.jsonl"
    benchmark = tmp_path / "benchmark"
    main(["freeze-benchmark", str(corpus), str(cases), str(benchmark)])
    capsys.readouterr()

    def run(mode: str) -> tuple[dict[str, Any], dict[str, Any]]:
        output = tmp_path / mode
        flags = [] if mode == "predicted" else ["--journey-scope", mode]
        main(
            [
                "evaluate",
                str(corpus),
                str(cases),
                str(output),
                "--benchmark",
                str(benchmark),
                "--split",
                "dev",
                "--retrieval-only",
                "--top-k",
                "1",
                *flags,
            ]
        )
        out = json.loads(capsys.readouterr().out)
        assert out == json.loads((output / "report.json").read_bytes())
        assert out["journey_scope"]["mode"] == mode
        assert all(f"coverage@{k}" in out["summary"]["retrieval"] for k in (1, 5, 20))
        assert all(
            f"coverage@{k}" in out["benchmark"]["by_journey"]["purchase"] for k in (1, 5, 20)
        )
        rows = [json.loads(line) for line in (output / "cases.jsonl").read_bytes().splitlines()]
        assert len(rows) == 4
        assert all(len(item["retrieved"]) <= 1 for item in rows)
        return out, next(item for item in rows if item["id"] == "defective-purchase")

    full, baseline = run("none")
    predicted, scoped = run("predicted")
    oracle, routed = run("oracle")
    assert "upper bound" in oracle["journey_scope"]["label"]
    assert baseline["retrieved"] == ["lexuz:-6257288:uz_latn:0:254"]
    assert baseline["applied_journey"] is None
    assert scoped["predicted_journey"] == scoped["applied_journey"] == "purchase"
    assert routed["predicted_journey"] == routed["applied_journey"] == "purchase"
    assert scoped["retrieved"] == routed["retrieved"] == ["lexuz:-4704:uz_latn:0:13"]
    assert full["benchmark"]["by_journey"]["purchase"]["coverage@1"]["value"] == 0
    assert predicted["benchmark"]["by_journey"]["purchase"]["coverage@1"]["value"] == 1
    assert oracle["benchmark"]["by_journey"]["purchase"]["coverage@1"]["value"] == 1
    assert oracle["summary"]["journey_detection"] == predicted["summary"]["journey_detection"]


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_evaluate_loads_corpus_vectors_and_reports_lineage_and_timing(
    mode: str,
    corpus: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeEncoder()
    monkeypatch.setattr("huquqim_ml.cli.BgeEncoder", lambda *args, **kwargs: fake)
    monkeypatch.setattr("huquqim_ml.retrieval.release.BgeEncoder", lambda *args, **kwargs: fake)
    path = tmp_path / "cases.jsonl"
    path.write_bytes(json_lines([row("dev", "dev", [[WAGE]]), row("test", "test", [[WAGE]])]))
    benchmark, vectors, output, model = (
        tmp_path / name for name in ("benchmark", "vectors", "output", "model")
    )
    main(["freeze-benchmark", str(corpus), str(path), str(benchmark)])
    main(["build-vectors", str(corpus), str(vectors), "--dense", str(model)])
    capsys.readouterr()
    args = [
        "evaluate",
        str(corpus),
        str(path),
        str(output),
        "--retrieval-only",
        "--retriever",
        mode,
        "--vectors",
        str(vectors),
        "--dense-model-dir",
        str(model),
        "--benchmark",
        str(benchmark),
        "--split",
        "dev",
        "--journey-scope",
        "predicted",
    ]
    main(args)
    result = json.loads(capsys.readouterr().out)
    assert result["lineage"]["retrieval"]["method"] == mode
    assert result["lineage"]["retrieval"]["model_revision"] == BGE_SPEC.revision
    assert result["lineage"]["retrieval"]["vector_manifest_sha256"] == sha256_hex(
        (vectors / "metadata.json").read_bytes()
    )
    assert result["lineage"]["benchmark"]["retrieval_revision"].startswith(f"{mode}-")
    assert result["summary"]["retrieval"]["latency_seconds"]["n"] == 1
    (case,) = (json.loads(line) for line in (output / "cases.jsonl").read_bytes().splitlines())
    assert case["id"] == "dev"
    assert case["applied_journey"] == "wages"
    assert case["retrieval_seconds"] >= 0

    metadata_path = vectors / "metadata.json"
    metadata = json.loads(metadata_path.read_bytes())
    metadata_path.write_text(json.dumps(metadata | {"corpus_manifest_sha256": "0" * 64}))
    fresh = [str(output) + "-again" if arg == str(output) else arg for arg in args]
    with pytest.raises(SystemExit, match="1"):
        main(fresh)
    assert "belong to a different corpus" in capsys.readouterr().err
    assert metadata.pop("index_shape") == "release-index-v1"
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(SystemExit, match="1"):
        main(fresh)
    assert "rerun build-vectors" in capsys.readouterr().err


def test_evaluate_uses_detected_locale_unless_oracle_mode_is_enabled(
    corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dev = row("dev", "dev", [[WAGE]])
    dev["question"] = "Иш ҳақи қачон?"
    dev["benchmark"]["input_locale"] = "ru"  # Force a difference from detected Uzbek Cyrillic.
    rows = tmp_path / "cases.jsonl"
    rows.write_bytes(json_lines([dev, row("test", "test", [[WAGE]])]))
    frozen = tmp_path / "frozen"
    main(["freeze-benchmark", str(corpus), str(rows), str(frozen)])
    capsys.readouterr()

    for name, flags in (("detected", []), ("oracle", ["--oracle-locale"])):
        main(
            [
                "evaluate",
                str(corpus),
                str(rows),
                str(tmp_path / name),
                "--benchmark",
                str(frozen),
                "--split",
                "dev",
                "--retrieval-only",
                *flags,
            ]
        )
        report = json.loads(capsys.readouterr().out)
        assert report["lineage"]["retrieval"]["input_locale_mode"] == name
        assert report["summary"]["retrieval"]["coverage@1"]["value"] == (name == "detected")
