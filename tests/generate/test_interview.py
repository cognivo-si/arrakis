"""Interview mode: a follow-up must quote the condition in the law it checks."""

import asyncio
import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from jsonschema import Draft7Validator

from huquqim_ml.contracts import definition
from huquqim_ml.generate import (
    Completion,
    GenerateRequest,
    build_messages,
    build_request,
    generate,
    reply_schema,
    verify_response,
)
from huquqim_ml.generate.http import AsyncChatClient
from huquqim_ml.generate.prompt import prompt_version
from huquqim_ml.retrieval import Hit

FIXTURE = json.loads(
    (Path(__file__).parent.parent / "fixtures" / "generate_example.json").read_text("utf-8")
)
PASSAGE_ID = "fixture-P3-v1"
CLAIM_QUOTE = "ijarachini kamida bir oy oldin yozma ogohlantiradi"
CONDITION_QUOTE = "shartnomani muddatidan oldin bekor qilish uchun"
QUESTION = "Shartnomangiz muddati hali tugamaganmi?"


def interview_request(
    steps: list[dict[str, Any]] | None = None, questions_left: int = 3
) -> GenerateRequest:
    request = copy.deepcopy(FIXTURE["request"])
    request |= {
        "desired_outcome": "Uyda yana bir oy qolish",
        "interview": steps or [],
        "questions_left": questions_left,
    }
    return cast(GenerateRequest, request)


def step(quote: str = CONDITION_QUOTE, answer: str = "ha") -> dict[str, Any]:
    return {
        "question": QUESTION,
        "condition": {"provision_version_id": PASSAGE_ID, "quote": quote},
        "answer": answer,
    }


def response(follow_up: dict[str, Any] | None, **changes: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "request_id": FIXTURE["request"]["request_id"],
        "model_revision": "fake-llm-1",
        "abstain": False,
        "claims": [
            {
                "text": "Ogohlantirish kamida bir oy oldin yozma bo'ladi.",
                "citations": [{"provision_version_id": PASSAGE_ID, "quote": CLAIM_QUOTE}],
            }
        ],
        "follow_up_question": None,
        "risk_flags": [],
        "follow_up": follow_up,
    }
    return body | changes


def follow_up(quote: str = CONDITION_QUOTE, options: list[str] | None = None) -> dict[str, Any]:
    return {
        "text": QUESTION,
        "condition": {"provision_version_id": PASSAGE_ID, "quote": quote},
        "options": ["Ha", "Yo'q"] if options is None else options,
    }


@dataclass
class FakeModel:
    reply: str
    model: str = "fake-llm-1"
    calls: list[tuple[list[dict[str, str]], dict[str, Any]]] = field(default_factory=list)

    def complete(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> Completion:
        self.calls.append((messages, schema))
        return Completion(self.reply)


def model_reply(follow_up: dict[str, Any] | None) -> str:
    return json.dumps(
        {
            "abstain": False,
            "claims": [
                {"text": "Sinov da'vosi.", "citations": [{"passage": 1, "quote": CLAIM_QUOTE}]}
            ],
            "follow_up": follow_up,
            "risk_flags": [],
        },
        ensure_ascii=False,
    )


# Contract


def test_contract_accepts_interview_fields_and_old_messages_still_validate() -> None:
    requests = Draft7Validator(definition("generate", "GenerateRequest"))
    responses = Draft7Validator(definition("generate", "GenerateResponse"))

    assert requests.is_valid(FIXTURE["request"])
    assert responses.is_valid(FIXTURE["response"])
    assert requests.is_valid(interview_request([step(answer="unknown")]))
    assert responses.is_valid(response(follow_up()))
    assert responses.is_valid(response(None))


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda r: r.update(questions_left=6), "budget above 5"),
        (lambda r: r["interview"].extend([step()] * 9), "more than 8 steps"),
        (lambda r: r["interview"].append(step(quote="qisqa")), "short condition quote"),
        (lambda r: r["interview"].append(step(answer=" ")), "blank answer"),
        (lambda r: r.update(desired_outcome="x" * 301), "goal too long"),
    ],
)
def test_contract_rejects_bad_interview_requests(change: Any, reason: str) -> None:
    request = interview_request()
    change(request)

    assert not Draft7Validator(definition("generate", "GenerateRequest")).is_valid(request), reason


def test_contract_rejects_too_many_options() -> None:
    validator = Draft7Validator(definition("generate", "GenerateResponse"))

    assert not validator.is_valid(response(follow_up(options=["a", "b", "c", "d", "e"])))


# Request builder


def provisions() -> dict[str, Any]:
    passage = FIXTURE["request"]["passages"][0]
    return {
        PASSAGE_ID: {
            "provision_version_id": PASSAGE_ID,
            "act_title": passage["act_title"],
            "article_locator": passage["locator"],
            "source_language": passage["source_language"],
            "source_text": passage["text"],
        }
    }


def build(**options: Any) -> GenerateRequest:
    return build_request(
        request_id="r1",
        release_id="fixture-2026-01",
        question="Chiqib ketishim kerakmi?",
        locale="uz_latn",
        domain="housing",
        provisions=provisions(),
        hits=[Hit(1, PASSAGE_ID, "Fixture §7", 1.0)],
        **options,
    )


def test_builder_adds_interview_fields_only_when_asked() -> None:
    plain = build()
    interview = build(interview=[step()], desired_outcome="Qolish", questions_left=2)

    assert "interview" not in plain and "desired_outcome" not in plain
    assert interview["interview"] == [step()]
    assert (interview["desired_outcome"], interview["questions_left"]) == ("Qolish", 2)
    assert Draft7Validator(definition("generate", "GenerateRequest")).is_valid(interview)


@pytest.mark.parametrize(
    "options",
    [
        {"desired_outcome": "Qolish"},
        {"interview": [step()] * 9},
        {"interview": [], "questions_left": 6},
    ],
)
def test_builder_rejects_inconsistent_interview_options(options: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        build(**options)


# Prompt


def test_prompt_shows_goal_interview_and_budget_only_in_interview_mode() -> None:
    plain = build_messages(cast(GenerateRequest, FIXTURE["request"]))
    interview = build_messages(interview_request([step(answer="unknown")], questions_left=2))

    assert "Goal:" not in plain[-1]["content"]
    assert "follow_up_question" in plain[0]["content"]
    user = interview[-1]["content"]
    assert user.startswith("Goal: Uyda yana bir oy qolish\nInterview so far:\n")
    assert f"1. Q: {QUESTION}\n   Checked condition (passage [" in user
    assert f']): "{CONDITION_QUOTE}"\n   A: unknown' in user
    assert "Questions left: 2\n\nQuestion: " in user
    assert "follow_up.quote" in interview[0]["content"]
    assert "follow_up_question" not in interview[0]["content"]


def test_prompt_names_a_condition_whose_passage_is_no_longer_retrieved() -> None:
    gone = step() | {"condition": {"provision_version_id": "other-v1", "quote": "eski shart"}}

    user = build_messages(interview_request([gone]))[-1]["content"]

    assert 'Checked condition (an earlier passage): "eski shart"' in user


def test_interview_rules_ground_risk_flags_in_the_persons_words() -> None:
    system = build_messages(interview_request())[0]["content"]
    plain = build_messages(cast(GenerateRequest, FIXTURE["request"]))[0]["content"]

    assert "A risk flag needs the person's own words" in system
    assert "A risk flag needs the person's own words" not in plain


def test_prompt_version_follows_the_mode() -> None:
    assert prompt_version(cast(GenerateRequest, FIXTURE["request"])) == "generate-v2.1"
    assert prompt_version(interview_request()) == "generate-v3.2"


def test_interview_reply_schema_asks_for_a_cited_follow_up() -> None:
    schema = reply_schema(2, interview=True)
    Draft7Validator.check_schema(schema)
    validator = Draft7Validator(schema)
    good = json.loads(
        model_reply({"text": "?", "passage": 2, "quote": CONDITION_QUOTE, "options": []})
    )

    assert "follow_up_question" not in schema["properties"]
    assert validator.is_valid(good)
    assert validator.is_valid(json.loads(model_reply(None)))
    assert not validator.is_valid(good | {"follow_up": good["follow_up"] | {"passage": 3}})


# Service


def test_generate_maps_the_condition_passage_and_hides_the_plain_question() -> None:
    model = FakeModel(
        model_reply({"text": QUESTION, "passage": 1, "quote": CONDITION_QUOTE, "options": ["Ha"]})
    )

    result = generate(interview_request(), model)

    assert result.prompt_version == "generate-v3.2"
    assert result.response is not None
    assert result.response["follow_up_question"] is None
    assert result.response["follow_up"]["condition"] == {
        "provision_version_id": PASSAGE_ID,
        "quote": CONDITION_QUOTE,
    }
    assert result.verification.follow_up is not None
    assert result.verification.follow_up.condition.locator == "Fixture §7"
    assert result.verification.follow_up_question == QUESTION
    assert "follow_up" in model.calls[0][1]["properties"]


def test_generate_without_interview_keeps_the_v2_response_shape() -> None:
    reply = json.loads(model_reply(None))
    del reply["follow_up"]
    reply["follow_up_question"] = QUESTION

    result = generate(cast(GenerateRequest, FIXTURE["request"]), FakeModel(json.dumps(reply)))

    assert result.response is not None
    assert "follow_up" not in result.response
    assert result.verification.follow_up_question == QUESTION


# Verifier


def test_keeps_a_follow_up_whose_condition_is_in_the_passage() -> None:
    result = verify_response(
        interview_request(), response(follow_up(options=["Ha", "Ha ", "Yo'q"]))
    )

    assert result.outcome == "answer"
    assert result.follow_up is not None
    assert result.follow_up.options == ("Ha", "Yo'q")
    assert result.follow_up_dropped is None


@pytest.mark.parametrize(
    ("quote", "reason"),
    [
        ("shartnomani istalgan vaqtda bekor qilish", "quote_not_found"),
        ("qisqa matn", "quote_not_found"),
        ("bekor      ", "short_quote"),
    ],
)
def test_a_follow_up_with_an_unverified_condition_is_dropped_but_claims_stay(
    quote: str, reason: str
) -> None:
    result = verify_response(interview_request(), response(follow_up(quote)))

    assert result.outcome == "answer" and len(result.claims) == 1
    assert (result.follow_up, result.follow_up_question) == (None, None)
    assert result.follow_up_dropped == reason


def test_a_condition_in_a_passage_that_was_not_sent_is_dropped() -> None:
    bad = follow_up() | {
        "condition": {"provision_version_id": "other-v1", "quote": CONDITION_QUOTE}
    }

    result = verify_response(interview_request(), response(bad))

    assert result.follow_up_dropped == "unknown_passage"


@pytest.mark.parametrize(
    "asked",
    [
        CONDITION_QUOTE,
        "muddatidan oldin bekor qilish",
        "Ijaraga beruvchi shartnomani muddatidan oldin bekor qilish uchun",
    ],
)
def test_a_question_about_a_condition_already_asked_is_dropped(asked: str) -> None:
    request = interview_request([step(quote=asked, answer="unknown")])

    result = verify_response(request, response(follow_up()))

    assert result.follow_up_dropped == "already_asked"
    assert result.outcome == "answer"


def test_a_different_condition_in_the_same_passage_may_be_asked() -> None:
    earlier = step(quote="kamida bir oy oldin yozma ogohlantiradi") | {
        "question": "Ogohlantirish yozma bo'ldimi?"
    }

    result = verify_response(interview_request([earlier]), response(follow_up()))

    assert result.follow_up is not None


@pytest.mark.parametrize(
    "earlier", [QUESTION, f"  {QUESTION.upper()}  ", QUESTION.rstrip("?").replace("'", "ʻ")]
)
def test_the_same_question_text_is_a_repeat_whatever_condition_it_quotes(earlier: str) -> None:
    other_condition = step(quote="kamida bir oy oldin yozma ogohlantiradi") | {"question": earlier}

    result = verify_response(interview_request([other_condition]), response(follow_up()))

    assert result.follow_up_dropped == "already_asked"


def test_no_follow_up_once_the_budget_is_spent() -> None:
    result = verify_response(interview_request(questions_left=0), response(follow_up()))

    assert (result.follow_up, result.follow_up_dropped) == (None, "budget_spent")


def test_a_follow_up_survives_professional_help() -> None:
    result = verify_response(interview_request(), response(follow_up(), risk_flags=["court"]))

    assert result.outcome == "professional_help"
    assert result.follow_up is not None


# HTTP endpoint


def test_endpoint_abstention_keeps_the_interview_shape() -> None:
    request = interview_request()

    async def run() -> dict[str, Any]:
        transport = httpx.MockTransport(lambda _: httpx.Response(200, json={"choices": []}))
        async with httpx.AsyncClient(base_url="http://model.test/v1", transport=transport) as up:
            return await AsyncChatClient(up, "lab-model", "rev-1").generate_response(dict(request))

    result = asyncio.run(run())

    assert result["abstain"] is True and result["follow_up"] is None
    assert Draft7Validator(definition("generate", "GenerateResponse")).is_valid(result)


def test_endpoint_removes_follow_up_that_repeats_an_answered_condition() -> None:
    request = interview_request([step()])
    reply = model_reply(
        {"text": QUESTION, "passage": 1, "quote": CONDITION_QUOTE, "options": ["Ha", "Yo'q"]}
    )

    async def run() -> None:
        transport = httpx.MockTransport(
            lambda _: httpx.Response(200, json={"choices": [{"message": {"content": reply}}]})
        )
        async with httpx.AsyncClient(base_url="http://model.test/v1", transport=transport) as up:
            result = await AsyncChatClient(up, "lab-model", "rev").generate_verified(dict(request))
        assert result.body["follow_up"] is None
        assert result.verification.follow_up_dropped == "already_asked"
        assert result.verification.outcome == "answer"

    asyncio.run(run())
