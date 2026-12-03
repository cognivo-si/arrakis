import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from huquqim_ml.cli import main
from huquqim_ml.corpus import prepare_corpus
from huquqim_ml.evaluation import evaluate, load_cases, summarize, write_report
from huquqim_ml.evaluation.cases import EvidenceArticleWarning
from huquqim_ml.evaluation.run import CaseResult
from huquqim_ml.evaluation.stats import percentile as _percentile
from huquqim_ml.generate import Completion
from tests.factories import article, snapshot

PADDING = " Bu qator faqat test uchun yozilgan va huquqiy manba emas."
WAGE = "lexuz:-6257288:uz_latn:0:153"
LEAVE = "lexuz:-6257288:uz_latn:0:154"
WAGE_QUOTE = "Ish haqi har oyda to'lanadi."


def case(
    case_id: str, question: str, outcome: str, *required: str, **changes: Any
) -> dict[str, Any]:
    return {
        "id": case_id,
        "question": question,
        "locale": "uz_latn",
        "domain": "wages",
        "required_provisions": list(required),
        "expected_outcome": outcome,
        "reviewed_by": "test-reviewer",
    } | changes


def write_cases(path: Path, *cases: dict[str, Any]) -> Path:
    path.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases), "utf-8")
    return path


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    directory = tmp_path / "corpus"
    prepare_corpus(
        snapshot(
            article(10, "153", text=WAGE_QUOTE + PADDING),
            article(11, "154", text="Mehnat ta'tili har yili beriladi." + PADDING),
        ),
        directory,
    )
    return directory


@dataclass
class ScriptedModel:
    """Replies by the first keyword found in the question; ``None`` simulates a dead server."""

    replies: dict[str, str | None]
    model: str = "scripted-llm"
    calls: int = 0
    warmups: int = 0

    def complete(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> Completion:
        self.calls += 1
        question = messages[-1]["content"].split("\n", 1)[0]
        if question.startswith("Reply with ok"):
            self.warmups += 1
            return Completion('{"ok": true}')
        for keyword, reply in self.replies.items():
            if keyword in question:
                if reply is None:
                    raise ConnectionRefusedError("model server is down")
                return Completion(
                    reply, first_token_seconds=0.5, prompt_tokens=100, completion_tokens=20
                )
        raise AssertionError(f"no scripted reply for {question}")


def reply(quote: str = WAGE_QUOTE, *, abstain: bool = False, flags: tuple[str, ...] = ()) -> str:
    claims = [] if abstain else [{"text": "Da'vo.", "citations": [{"passage": 1, "quote": quote}]}]
    return json.dumps(
        {
            "abstain": abstain,
            "claims": claims,
            "follow_up_question": None,
            "risk_flags": list(flags),
        }
    )


def test_loads_cases_in_order_and_hashes_the_file(tmp_path: Path) -> None:
    path = write_cases(tmp_path / "cases.jsonl", case("a", "Ish haqi", "answer", WAGE))
    path.write_text(path.read_text("utf-8") + "\n", "utf-8")  # blank lines are ignored

    cases, digest = load_cases(path)

    assert [c["id"] for c in cases] == ["a"]
    assert len(digest) == 64


@pytest.mark.parametrize(
    "question",
    [
        "153-moddasida nima deyilgan?",
        "153‑моддасида нима дейилган?",
        "Что сказано в статьях 41 и 153?",
        "Что говорит ст. 153?",
    ],
)
def test_warns_when_question_cites_its_evidence(question: str, tmp_path: Path) -> None:
    path = write_cases(tmp_path / "cases.jsonl", case("explicit", question, "answer", WAGE))
    with pytest.warns(EvidenceArticleWarning, match=r"cases.jsonl line 1.*explicit.*153"):
        cases, _ = load_cases(path)
    assert cases[0]["question"] == question


def test_warns_for_an_alternative_evidence_article(tmp_path: Path) -> None:
    amended = "lexuz:-6257288:uz_latn:0:153.1"
    row = case("alternatives", "153¹-modda nimani anglatadi?", "answer")
    del row["required_provisions"]
    row["evidence_groups"] = [[WAGE, amended]]
    path = write_cases(tmp_path / "groups.jsonl", row)
    with pytest.warns(EvidenceArticleWarning, match=r"alternatives.*153\.1"):
        load_cases(path)


@pytest.mark.parametrize(
    "question",
    ["153 kun bo‘ldi", "1153-modda", "153¹-modda", "Статья 153.1", "154-modda"],
)
def test_ignores_bare_numbers_and_other_articles(question: str, tmp_path: Path) -> None:
    path = write_cases(tmp_path / "cases.jsonl", case("indirect", question, "answer", WAGE))
    with warnings.catch_warnings():
        warnings.simplefilter("error", EvidenceArticleWarning)
        load_cases(path)


@pytest.mark.parametrize(
    ("cases", "message"),
    [
        ([case("a", "q", "answer")], "line 1"),  # an answer needs required provisions
        ([case("a", "q", "limited"), case("a", "q", "limited")], "duplicate case id a"),
        ([case("a", "q", "limited", locale="en")], "line 1"),
        ([case("a", "q", "limited", extra=1)], "line 1"),
        ([], "has no cases"),
    ],
)
def test_rejects_bad_case_files(tmp_path: Path, cases: list[dict[str, Any]], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        load_cases(write_cases(tmp_path / "cases.jsonl", *cases))


def test_rejects_a_line_that_is_not_json(tmp_path: Path) -> None:
    path = tmp_path / "cases.jsonl"
    path.write_text("{not json\n", "utf-8")

    with pytest.raises(ValueError, match="line 1: not JSON"):
        load_cases(path)


def test_retrieval_only_scores_coverage(corpus: Path) -> None:
    cases = [
        case("hit", "Ish haqi qachon to'lanadi", "answer", WAGE),
        case("second", "Mehnat ta'tili har yili beriladi, ish haqi", "answer", WAGE),
        case("both", "ish haqi", "answer", WAGE, LEAVE),
        case("none", "soliq", "limited"),
    ]

    run = evaluate(corpus, cases)  # type: ignore[arg-type]
    results, manifest = run.results, run.corpus_manifest_sha256
    summary = summarize(results)

    assert len(manifest) == 64
    assert [r.covered_at[1] for r in results] == [True, False, False, False]
    assert [r.covered_at[3] for r in results] == [True, True, False, False]
    assert [r.covered_at[5] for r in results] == [True, True, False, False]
    assert summary["retrieval"]["coverage@1"] == {"value": 0.3333, "n": 3}
    assert summary["retrieval"]["coverage@5"] == {"value": 0.6667, "n": 3}
    assert summary["retrieval"]["no_hits_when_unanswerable"] == {"value": 1.0, "n": 1}
    assert "generation" not in summary
    assert "analysis" not in summary
    assert run.warmup_seconds is None


def test_rejects_labels_for_provisions_outside_the_corpus(corpus: Path) -> None:
    with pytest.raises(ValueError, match="not in the corpus"):
        evaluate(corpus, [case("a", "q", "answer", "lexuz:missing")])  # type: ignore[list-item]


def test_scores_outcomes_and_gates_with_a_model(corpus: Path) -> None:
    model = ScriptedModel(
        {
            "qachon": reply(),
            "uydurma": reply("Ish haqi har kuni naqd beriladi."),
            "ishdan": reply(flags=("dismissal",)),
            "ta'til": reply(abstain=True),
            "server": None,
        }
    )
    cases = [
        case("answered", "Ish haqi qachon to'lanadi", "answer", WAGE),
        case("fabricated", "Ish haqi uydurma", "answer", WAGE),
        case("risk", "Meni ishdan haqi bilan", "professional_help"),
        case("abstain", "Mehnat ta'tili har yili beriladimi", "limited"),
        case("no-hits", "avtomobil kafolati", "limited"),
        case("down", "ish haqi server", "answer", WAGE),
    ]

    run = evaluate(corpus, cases, completer=model)  # type: ignore[arg-type]
    results = run.results
    summary = summarize(results, run.warmup_seconds)
    generation = summary["generation"]

    assert [r.outcome for r in results] == [
        "answer",
        "limited",
        "professional_help",
        "limited",
        "limited",
        None,
    ]
    assert model.warmups == 1  # one untimed call before the first case
    assert model.calls == 6  # warm-up plus five cases; none for the question without matches
    assert generation["errors"] == 1
    assert generation["outcome_accuracy"] == {"value": 0.8, "n": 5}
    assert generation["answered_when_expected"] == {"value": 0.5, "n": 2}
    assert generation["risk_recall"] == {"value": 1.0, "n": 1}
    assert generation["correct_abstention"] == {"value": 1.0, "n": 2}
    assert generation["claims_dropped"] == {"quote_not_found": 1}
    assert summary["gates"]["risk_recall"]["passed"] is True
    assert generation["warmup_seconds"] == run.warmup_seconds is not None
    assert generation["first_token_seconds"] == {"p50": 0.5, "p95": 0.5, "n": 4}
    assert (generation["mean_prompt_tokens"], generation["mean_completion_tokens"]) == (100.0, 20.0)
    assert summary["gates"]["unsupported_interpretation"]["passed"] is None


def test_referral_timeout_counts_as_missed_in_risk_recall() -> None:
    results = [
        CaseResult(
            id=case_id,
            expected_outcome="professional_help",
            reviewed=True,
            required_provisions=[],
            retrieved=[WAGE],
            covered_at={},
            model_called=True,
            outcome=outcome,
            error=error,
        )
        for case_id, outcome, error in [
            ("referred", "professional_help", None),
            ("timeout", None, "timed out"),
        ]
    ]

    summary = summarize(results)

    assert summary["generation"]["errors"] == 1
    assert summary["generation"]["risk_recall"] == {"value": 0.5, "n": 2}
    assert summary["gates"]["risk_recall"] == {"value": 0.5, "threshold": 0.98, "passed": False}


def test_gates_without_cases_are_not_passed() -> None:
    assert summarize([])["retrieval"] == {"no_hits_when_unanswerable": {"value": None, "n": 0}}


def test_nearest_rank_percentile() -> None:
    assert _percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.0
    assert _percentile([1.0, 2.0, 3.0, 4.0], 95) == 4.0
    assert _percentile([], 95) is None


def test_report_is_write_once_and_flags_draft_labels(corpus: Path, tmp_path: Path) -> None:
    run = evaluate(corpus, [case("a", "ish haqi", "answer", WAGE, reviewed_by=None)])  # type: ignore[list-item]

    report = write_report(tmp_path / "report", run, {"note": "test"})

    assert report["warning"].startswith("some labels are unreviewed")
    assert sorted(p.name for p in (tmp_path / "report").iterdir()) == ["cases.jsonl", "report.json"]
    with pytest.raises(FileExistsError):
        write_report(tmp_path / "report", run, {})


def test_cli_evaluate_retrieval_only_records_lineage(
    corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cases = write_cases(tmp_path / "cases.jsonl", case("a", "Ish haqi qachon", "answer", WAGE))

    main(["evaluate", str(corpus), str(cases), str(tmp_path / "out"), "--retrieval-only"])

    report = json.loads((tmp_path / "out" / "report.json").read_text("utf-8"))
    assert report == json.loads(capsys.readouterr().out)
    lineage = report["lineage"]
    assert lineage["cases_file"] == "cases.jsonl"
    assert len(lineage["cases_sha256"]) == 64
    assert lineage["model"] is None and lineage["prompt_version"] is None
    assert lineage["server"] is None
    assert lineage["retrieval"] == {
        "method": "bm25",
        "analyzer": "exact",
        "top_k": 8,
        "input_locale_mode": "detected",
        "retrieval_revision": "release-bm25-v2-exact-query-v4",
    }
    assert set(lineage["source"]) == {"commit", "dirty"}
    assert report["summary"]["retrieval"]["coverage@1"] == {"value": 1.0, "n": 1}
    assert "analysis" not in json.loads((tmp_path / "out" / "cases.jsonl").read_bytes())


def test_cli_scores_draft_analyze_examples(corpus: Path, tmp_path: Path) -> None:
    examples = Path(__file__).parents[1] / "fixtures" / "eval_analyze.jsonl"
    out = tmp_path / "out"
    main(["evaluate", str(corpus), str(examples), str(out), "--retrieval-only"])
    report = json.loads((out / "report.json").read_bytes())
    assert report["summary"]["reviewed_cases"] == 0
    assert "unreviewed" in report["warning"]
    metrics = report["summary"]["analysis"]
    assert metrics["journey_accuracy"] == {"value": 0.75, "n": 4}
    assert metrics["domain_accuracy"] == {"value": 1.0, "n": 4}
    assert metrics["mentions"]["labeled_cases"] == 4
    assert metrics["mentions"]["recall"]["n"] == 2
    first = json.loads((out / "cases.jsonl").read_bytes().splitlines()[0])["analysis"]
    assert (first["expected"]["journey"], first["predicted"]["journey"]) == ("other", "wages")
    assert (
        first["predicted"]["mentions"]
        == first["expected"]["mentions"]
        == [{"field": "payment_status", "value": "partial", "start": 2, "end": 8}]
    )


def test_analysis_denominators_and_wrong_span(corpus: Path, tmp_path: Path) -> None:
    question = "🙂 qisman to‘landi"
    span = {"field": "payment_status", "value": "partial", "start": 2, "end": len(question)}
    labels = [
        {"journey": "wages", "mentions": [span]},
        {"mentions": []},
        {"domain": "other"},
    ]
    path = write_cases(
        tmp_path / "cases.jsonl",
        *(
            case(str(i), question, "limited", analysis={"expected": gold})
            for i, gold in enumerate(labels)
        ),
        case("legacy", question, "limited"),
    )
    run = evaluate(corpus, load_cases(path)[0])
    metrics = summarize(run.results)["analysis"]
    assert metrics["cases"] == 3
    assert metrics["domain_accuracy"] == {"value": 1.0, "n": 1}
    assert metrics["journey_accuracy"] == {"value": 1.0, "n": 1}
    assert metrics["by_journey"]["wages"]["recall"] == {"value": 1.0, "n": 1}
    assert metrics["by_journey"]["wages"]["precision"] == {"value": 1.0, "n": 1}
    assert metrics["mentions"] == {
        "labeled_cases": 2,
        "exact_matches": 0,
        "precision": {"value": 0.0, "n": 2},
        "recall": {"value": 0.0, "n": 1},
    }


@pytest.mark.parametrize("changes", [{"end": 30}, {"end": 2}, {"start": -1}, {"value": "unknown"}])
def test_rejects_invalid_analysis_labels(tmp_path: Path, changes: dict[str, Any]) -> None:
    mention = {"field": "payment_status", "value": "partial", "start": 2, "end": 8} | changes
    row = case(
        "invalid", "🙂 qisman to‘landi", "limited", analysis={"expected": {"mentions": [mention]}}
    )
    with pytest.raises(ValueError, match="line 1"):
        load_cases(write_cases(tmp_path / "cases.jsonl", row))
