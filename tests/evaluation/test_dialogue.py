import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from huquqim_ml.corpus import prepare_corpus
from huquqim_ml.evaluation.dialogue import (
    Dialogue,
    load_dialogues,
    load_procedure_cards,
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
    assert all("expected_risk_flags" in d for d in dialogues)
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
        ({"split": "train"}, "split must be dev or test"),
        ({"expected_risk_flags": ["maybe"]}, "expected_risk_flags must be"),
        ({"expected_risk_flags": ["court", "court"]}, "expected_risk_flags must be"),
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
    assert second.proposed_follow_up_text == QUESTION
    assert second.proposed_condition_provision == WAGE
    second_prompt = model.calls[2][-1]["content"]
    assert "Goal: Oyligimni olish" in second_prompt
    assert (
        f'1. Q: {QUESTION}\n   Checked condition (passage [1]): "{CONDITION_QUOTE}"\n'
        "   A: Shartnomada muddat yo'q"
    ) in second_prompt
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


def test_risk_flags_are_recorded_per_turn_and_counted(corpus: Path) -> None:
    flagged = reply(follow_up=False) | {"risk_flags": ["large_amount", "dismissal"]}

    run = run_dialogues(corpus, [dialogue()], ScriptedModel([flagged]))

    (turn,) = run.results[0].turns
    assert turn.outcome == "professional_help"
    assert turn.risk_flags == ["dismissal", "large_amount"]
    summary = summarize_dialogues(run.results)
    assert summary["risk_flags"] == {
        "turns_flagged": 1,
        "flags": {"dismissal": 1, "large_amount": 1},
    }


def test_risk_recall_counts_analyze_cues_and_model_flags_against_labels(corpus: Path) -> None:
    risky_by_cue = dialogue(
        id="dlg-dismissal",
        story="Ish haqi oyligimni bermayapti, meni ishdan bo'shatmoqchi.",
        expected_risk_flags=["dismissal"],
    )
    risky_missed = dialogue(id="dlg-fraud", expected_risk_flags=["criminal"])
    safe_flagged = dialogue(id="dlg-safe", expected_risk_flags=[])
    unlabeled = dialogue(id="dlg-unlabeled")
    flagged = reply(follow_up=False) | {"risk_flags": ["court"]}
    model = ScriptedModel(
        [reply(follow_up=False), reply(follow_up=False), flagged, reply(follow_up=False)]
    )

    run = run_dialogues(corpus, [risky_by_cue, risky_missed, safe_flagged, unlabeled], model)

    risk = summarize_dialogues(run.results)["risk"]
    assert run.results[0].analyze_risk_cues == ["dismissal"]
    assert (risk["labeled_dialogues"], risk["risky_dialogues"]) == (3, 2)
    assert (risk["recall"], risk["model_recall"]) == (0.5, 0.0)
    assert risk["missed"] == ["dlg-fraud"]
    assert risk["flagged_without_risk"] == ["dlg-safe"]
    assert risk["false_referral_rate"] == 1.0
    assert risk["gate"]["passed"] is False


def test_without_risk_labels_the_risk_gate_has_no_verdict(corpus: Path) -> None:
    run = run_dialogues(corpus, [dialogue()], ScriptedModel([reply(follow_up=False)]))

    gate = summarize_dialogues(run.results)["risk"]["gate"]

    assert gate == {"value": None, "threshold": 0.98, "passed": None}


def test_an_answer_citing_a_cut_article_is_listed_for_a_lawyer(tmp_path: Path) -> None:
    corpus = tmp_path / "long"
    filler = "".join(f"{n}. Boshqa umumiy qoida bayon etiladi.\n" for n in range(250))
    prepare_corpus(snapshot(article(10, "253", text=TEXT + "\n" + filler)), corpus)

    run = run_dialogues(corpus, [dialogue()], ScriptedModel([reply(follow_up=False)]))

    (turn,) = run.results[0].turns
    assert turn.excerpted_provisions == [WAGE] and turn.cited == [WAGE]
    excerpts = summarize_dialogues(run.results)["excerpts"]
    assert excerpts == {
        "turns_with_excerpts": 1,
        "turns_citing_excerpts": 1,
        "spot_check": ["dlg-test-1#0"],
    }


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


CARD = {
    "domain": "wages",
    "card_id": "card-wages-1",
    "title": "Ish haqi shikoyati",
    "text": "SINOV KARTASI. Davlat mehnat inspeksiyasiga 10 kun ichida ariza bering.",
}


def plan_reply() -> dict[str, Any]:
    body = reply(follow_up=False)
    body["plan"] = {
        "options": [
            {
                "title": "Inspeksiyaga murojaat",
                "fits_goal": True,
                "steps": [
                    {
                        "kind": "where_to_submit",
                        "text": "Mehnat inspeksiyasiga 10 kun ichida ariza bering.",
                        "citations": [
                            {"source": 2, "quote": "Davlat mehnat inspeksiyasiga 10 kun ichida"}
                        ],
                    },
                    {
                        "kind": "deadline",
                        "text": "20 kun ichida sudga boring.",
                        "citations": [{"source": 1, "quote": CLAIM_QUOTE}],
                    },
                ],
            }
        ]
    }
    return body


def test_plan_mode_sends_domain_cards_and_counts_surviving_steps(
    corpus: Path, tmp_path: Path
) -> None:
    path = tmp_path / "cards.jsonl"
    path.write_text(json.dumps(CARD, ensure_ascii=False), encoding="utf-8")
    cards = load_procedure_cards(path)
    model = ScriptedModel([plan_reply()])

    run = run_dialogues(corpus, [dialogue()], model, plan=True, procedure_cards=cards)

    assert "Source: Procedure card: Ish haqi shikoyati" in model.calls[1][-1]["content"]
    (turn,) = run.results[0].turns
    assert (turn.plan_steps_proposed, turn.plan_steps_kept) == (2, 1)
    assert turn.plan_dropped == {"unsupported_number": 1}
    plan = summarize_dialogues(run.results)["plan"]
    assert plan == {
        "steps_proposed": 2,
        "steps_kept": 1,
        "step_pass_rate": 0.5,
        "dropped": {"unsupported_number": 1},
        "dialogues_ending_with_plan": 1,
    }


def test_cards_without_plan_mode_are_rejected(corpus: Path) -> None:
    with pytest.raises(ValueError, match="plan mode"):
        run_dialogues(corpus, [dialogue()], ScriptedModel([]), procedure_cards={"wages": []})


@pytest.mark.parametrize(
    ("rows", "problem"),
    [
        ([CARD | {"extra": "x"}], "needs domain"),
        ([CARD | {"title": " "}], "non-empty strings"),
        ([CARD, CARD], "duplicate card_id"),
        ([CARD | {"card_id": f"c{i}"} for i in range(9)], "more than 8"),
    ],
)
def test_malformed_card_files_are_rejected(
    tmp_path: Path, rows: list[dict[str, Any]], problem: str
) -> None:
    path = tmp_path / "cards.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")

    with pytest.raises(ValueError, match=problem):
        load_procedure_cards(path)
