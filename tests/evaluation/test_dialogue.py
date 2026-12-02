import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from huquqim_ml.corpus import prepare_corpus
from huquqim_ml.evaluation.dialogue import (
    Dialogue,
    load_dialogues,
    run_dialogues,
    simulated_answer,
    summarize_dialogues,
    write_dialogue_report,
)
from huquqim_ml.generate import Completion
from tests.factories import article, snapshot

REPOSITORY = Path(__file__).resolve().parents[2]
WAGE = "lexuz:-6257288:uz_latn:0:253"
TEXT = (
    "SINOV MATNI. Ish haqi har oyda kamida bir marta to'lanadi, agar mehnat shartnomasida "
    "boshqa muddat belgilanmagan bo'lsa."
)
CLAIM_QUOTE = "Ish haqi har oyda kamida bir marta to'lanadi"
CONDITION_QUOTE = "mehnat shartnomasida boshqa muddat belgilanmagan"
QUESTION = "Mehnat shartnomangizda to'lov muddati yozilganmi?"


def dialogue(**changes: Any) -> Dialogue:
    row: dict[str, Any] = {
        "id": "dlg-test-1",
        "split": "dev",
        "locale": "uz_latn",
        "domain": "wages",
        "story": "Ish haqi oyligimni bermayapti.",
        "desired_outcome": "Oyligimni olish",
        "facts": [
            {"about": ["SHARTNOMA"], "answer": "Shartnomada muddat yo'q"},
            {"about": ["muddat"], "answer": "ikkinchi fakt"},
        ],
        "evidence_groups": [[WAGE]],
        "reviewed_by": None,
    }
    return row | changes  # type: ignore[return-value]


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    directory = tmp_path / "corpus"
    prepare_corpus(snapshot(article(10, "253", text=TEXT), article(11, "254")), directory)
    return directory


@dataclass
class ScriptedModel:
    replies: list[dict[str, Any]]
    model: str = "fake-llm-1"
    calls: list[list[dict[str, str]]] = field(default_factory=list)

    def complete(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> Completion:
        self.calls.append(messages)
        if "ok" in schema["properties"]:
            return Completion('{"ok": true}')
        return Completion(json.dumps(self.replies.pop(0), ensure_ascii=False))


def reply(follow_up: bool = True) -> dict[str, Any]:
    return {
        "abstain": False,
        "claims": [
            {"text": "Oyda bir marta.", "citations": [{"passage": 1, "quote": CLAIM_QUOTE}]}
        ],
        "follow_up": (
            {"text": QUESTION, "passage": 1, "quote": CONDITION_QUOTE, "options": ["Ha", "Yo'q"]}
            if follow_up
            else None
        ),
        "risk_flags": [],
    }


def test_the_dialogue_set_in_the_repository_loads() -> None:
    dialogues, digest = load_dialogues(REPOSITORY / "experiments/questions/dialogues-v1.jsonl")

    assert len(dialogues) == 12 and len(digest) == 64
    assert len({d["id"] for d in dialogues}) == 12
    assert {d["locale"] for d in dialogues} == {"uz_latn", "ru"}


@pytest.mark.parametrize(
    ("row", "problem"),
    [
        ({"locale": "en"}, "unsupported locale"),
        ({"facts": [{"about": [], "answer": "x"}]}, "facts must be"),
        ({"evidence_groups": []}, "evidence_groups must be"),
        ({"story": " "}, "story must be"),
        ({"extra": 1}, "fields must be exactly"),
    ],
)
def test_malformed_dialogues_are_rejected(
    tmp_path: Path, row: dict[str, Any], problem: str
) -> None:
    path = tmp_path / "dialogues.jsonl"
    path.write_text(json.dumps(dict(dialogue()) | row), encoding="utf-8")

    with pytest.raises(ValueError, match=problem):
        load_dialogues(path)


def test_duplicate_dialogue_ids_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "dialogues.jsonl"
    path.write_text(json.dumps(dialogue()) + "\n" + json.dumps(dialogue()), encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate id"):
        load_dialogues(path)


def test_the_simulated_person_answers_from_the_first_matching_fact() -> None:
    person = dialogue()

    assert simulated_answer(person, "Shartnomangiz bormi?", "") == "Shartnomada muddat yo'q"
    assert simulated_answer(person, "Qachon?", "boshqa muddat") == "ikkinchi fakt"
    assert simulated_answer(person, "Qaysi shahar?", "boshqa matn") == "unknown"


def test_simulated_matching_ignores_apostrophe_variants() -> None:
    person = dialogue(facts=[{"about": ["do'kon"], "answer": "Do'kondan"}])

    assert simulated_answer(person, "Doʻkondan oldingizmi?", "") == "Do'kondan"


def test_a_dialogue_answers_a_verified_question_and_stops_on_a_repeat(corpus: Path) -> None:
    model = ScriptedModel([reply(), reply()])

    run = run_dialogues(corpus, [dialogue()], model, max_questions=3)

    first, second = run.results[0].turns
    assert (first.follow_up_text, first.answer) == (QUESTION, "Shartnomada muddat yo'q")
    assert first.covered and first.cited == [WAGE]
    assert second.follow_up_dropped == "already_asked" and second.answer is None
    second_prompt = model.calls[2][-1]["content"]
    assert "Goal: Oyligimni olish" in second_prompt
    assert f"1. Q: {QUESTION}\n   A: Shartnomada muddat yo'q" in second_prompt
    assert "Questions left: 2" in second_prompt

    summary = summarize_dialogues(run.results)
    assert summary["follow_ups"] | {"dropped": None} == {
        "proposed": 2,
        "verified": 1,
        "verified_rate": 0.5,
        "repeat_rate": 0.5,
        "dropped": None,
        "answered_from_facts": 1,
    }
    assert summary["final"]["cites_expected"] == 1
    assert summary["claim_quote_pass_rate"] == 1.0
    assert summary["gate"]["passed"] is False


def test_a_spent_budget_ends_the_dialogue_without_counting_against_the_model(
    corpus: Path,
) -> None:
    run = run_dialogues(corpus, [dialogue()], ScriptedModel([reply(), reply()]), max_questions=1)

    turns = run.results[0].turns
    assert [turn.questions_left for turn in turns] == [1, 0]
    assert turns[-1].follow_up_dropped == "budget_spent"
    summary = summarize_dialogues(run.results)
    assert (summary["follow_ups"]["verified_rate"], summary["gate"]["passed"]) == (1.0, True)


def test_a_dialogue_without_candidates_is_limited_without_a_model_call(corpus: Path) -> None:
    model = ScriptedModel([])

    run = run_dialogues(corpus, [dialogue(story="Zzz qqq?", domain="other")], model)

    (turn,) = run.results[0].turns
    assert (turn.outcome, turn.model_called, turn.retrieved) == ("limited", False, [])
    assert len(model.calls) == 1  # the warm-up only


def test_unknown_evidence_is_rejected_before_any_model_call(corpus: Path) -> None:
    model = ScriptedModel([])

    with pytest.raises(ValueError, match="not in the corpus"):
        run_dialogues(corpus, [dialogue(evidence_groups=[["missing-v1"]])], model)
    assert model.calls == []


def test_report_is_written_once_with_turn_rows(corpus: Path, tmp_path: Path) -> None:
    run = run_dialogues(corpus, [dialogue()], ScriptedModel([reply(follow_up=False)]))
    output = tmp_path / "report"

    report = write_dialogue_report(output, run, {"model": "fake-llm-1"})

    assert report["warning"].startswith("some dialogues are unreviewed")
    assert report["summary"]["follow_ups"]["verified_rate"] is None
    rows = (output / "turns.jsonl").read_text("utf-8").splitlines()
    assert json.loads(rows[0])["dialogue_id"] == "dlg-test-1"
    with pytest.raises(FileExistsError):
        write_dialogue_report(output, run, {})
