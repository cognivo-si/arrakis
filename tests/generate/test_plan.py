"""Plan mode: every step of the action plan quotes a passage or a lawyer's procedure card."""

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
    verify_response,
)
from huquqim_ml.generate.http import AsyncChatClient
from huquqim_ml.generate.prompt import prompt_version, request_reply_schema
from huquqim_ml.retrieval import Hit

FIXTURE = json.loads(
    (Path(__file__).parent.parent / "fixtures" / "generate_example.json").read_text("utf-8")
)
PASSAGE_ID = "fixture-P3-v1"
CLAIM_QUOTE = "ijarachini kamida bir oy oldin yozma ogohlantiradi"
CARD_ID = "card-housing-1"
CARD = {
    "card_id": CARD_ID,
    "title": "Ijara nizosi",
    "text": "SINOV KARTASI. Tuman fuqarolik sudiga 30 kun ichida da'vo arizasi beriladi. "
    "Shartnoma nusxasini saqlang.",
}
CARD_QUOTE = "Tuman fuqarolik sudiga 30 kun ichida da'vo arizasi beriladi"


def plan_request(cards: list[dict[str, Any]] | None = None) -> GenerateRequest:
    request = copy.deepcopy(FIXTURE["request"])
    request |= {
        "desired_outcome": "Uyda qolish",
        "interview": [],
        "questions_left": 0,
        "procedure_cards": [CARD] if cards is None else cards,
    }
    return cast(GenerateRequest, request)


def step(text: str, source: str = CARD_ID, quote: str = CARD_QUOTE, kind: str = "action") -> Any:
    return {"kind": kind, "text": text, "citations": [{"source_id": source, "quote": quote}]}


def response(*options: dict[str, Any], **changes: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "request_id": FIXTURE["request"]["request_id"],
        "model_revision": "fake-llm-1",
        "abstain": False,
        "claims": [
            {
                "text": "Bir oy oldin yozma ogohlantirish kerak.",
                "citations": [{"provision_version_id": PASSAGE_ID, "quote": CLAIM_QUOTE}],
            }
        ],
        "follow_up_question": None,
        "risk_flags": [],
        "follow_up": None,
        "plan": {"options": list(options)} if options else None,
    }
    return body | changes


def option(*steps: Any, title: str = "Sudga murojaat") -> dict[str, Any]:
    return {"title": title, "fits_goal": True, "steps": list(steps)}


# Contract


def test_contract_accepts_plan_mode_and_needs_interview_for_cards() -> None:
    requests = Draft7Validator(definition("generate", "GenerateRequest"))
    responses = Draft7Validator(definition("generate", "GenerateResponse"))
    without_interview = copy.deepcopy(FIXTURE["request"]) | {"procedure_cards": [CARD]}

    assert requests.is_valid(plan_request())
    assert requests.is_valid(plan_request(cards=[]))
    assert not requests.is_valid(without_interview)
    assert responses.is_valid(response(option(step("Sudga 30 kun ichida murojaat qiling."))))
    assert responses.is_valid(response())


@pytest.mark.parametrize(
    ("plan", "reason"),
    [
        ({"options": []}, "no options"),
        ({"options": [option()]}, "an option without steps"),
        ({"options": [option(step("x") | {"kind": "advice"})]}, "unknown step kind"),
        ({"options": [option(step("x") | {"citations": []})]}, "a step without citations"),
    ],
)
def test_contract_rejects_malformed_plans(plan: dict[str, Any], reason: str) -> None:
    validator = Draft7Validator(definition("generate", "GenerateResponse"))

    assert not validator.is_valid(response() | {"plan": plan}), reason


# Request builder


def build(**options: Any) -> GenerateRequest:
    passage = FIXTURE["request"]["passages"][0]
    provisions = {
        PASSAGE_ID: {
            "provision_version_id": PASSAGE_ID,
            "act_title": passage["act_title"],
            "article_locator": passage["locator"],
            "source_language": passage["source_language"],
            "source_text": passage["text"],
        }
    }
    return build_request(
        request_id="r1",
        release_id="fixture-2026-01",
        question="Chiqib ketishim kerakmi?",
        locale="uz_latn",
        domain="housing",
        provisions=provisions,  # type: ignore[arg-type]
        hits=[Hit(1, PASSAGE_ID, "Fixture §7", 1.0)],
        **options,
    )


def test_builder_adds_cards_in_interview_mode() -> None:
    request = build(interview=[], procedure_cards=[CARD])

    assert request["procedure_cards"] == [CARD]
    assert Draft7Validator(definition("generate", "GenerateRequest")).is_valid(request)


@pytest.mark.parametrize(
    "options",
    [
        {"procedure_cards": [CARD]},
        {"interview": [], "procedure_cards": [CARD, CARD]},
        {"interview": [], "procedure_cards": [CARD | {"card_id": PASSAGE_ID}]},
        {"interview": [], "procedure_cards": [CARD | {"card_id": f"c{i}"} for i in range(9)]},
    ],
)
def test_builder_rejects_bad_cards(options: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        build(**options)


# Prompt


def test_cards_are_numbered_after_the_passages() -> None:
    messages = build_messages(plan_request())

    user = messages[-1]["content"]
    assert "[1]\nSource: Fixture housing act, Fixture §7\nText: " in user
    assert "[2]\nSource: Procedure card: Ijara nizosi\nText: SINOV KARTASI." in user
    assert "Claims cite only passages, never procedure cards." in messages[0]["content"]
    assert prompt_version(plan_request()) == "generate-v4.2"


def test_reply_schema_lets_steps_cite_cards_but_claims_only_passages() -> None:
    schema = request_reply_schema(plan_request())
    Draft7Validator.check_schema(schema)
    plan = schema["properties"]["plan"]["anyOf"][1]
    step_source = plan["properties"]["options"]["items"]["properties"]["steps"]["items"]

    assert "plan" in schema["required"]
    assert step_source["properties"]["citations"]["items"]["properties"]["source"]["maximum"] == 2
    claim = schema["properties"]["claims"]["items"]["properties"]["citations"]["items"]
    assert claim["properties"]["passage"]["maximum"] == 1


def test_interview_without_cards_has_no_plan_in_the_reply() -> None:
    request = plan_request()
    del request["procedure_cards"]

    assert "plan" not in request_reply_schema(request)["properties"]
    assert prompt_version(request) == "generate-v3.2"


# Service


@dataclass
class FakeModel:
    reply: dict[str, Any]
    model: str = "fake-llm-1"
    calls: list[dict[str, Any]] = field(default_factory=list)

    def complete(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> Completion:
        self.calls.append(schema)
        return Completion(json.dumps(self.reply, ensure_ascii=False))


def test_generate_maps_step_sources_to_passages_and_cards() -> None:
    reply = {
        "abstain": False,
        "claims": [{"text": "Bir oy.", "citations": [{"passage": 1, "quote": CLAIM_QUOTE}]}],
        "follow_up": None,
        "risk_flags": [],
        "plan": {
            "options": [
                {
                    "title": "Sudga murojaat",
                    "fits_goal": True,
                    "steps": [
                        {
                            "kind": "evidence",
                            "text": "Ogohlantirish yozma bo'lishi kerak.",
                            "citations": [{"source": 1, "quote": CLAIM_QUOTE}],
                        },
                        {
                            "kind": "deadline",
                            "text": "Sudga 30 kun ichida murojaat qiling.",
                            "citations": [{"source": 2, "quote": CARD_QUOTE}],
                        },
                    ],
                }
            ]
        },
    }

    result = generate(plan_request(), FakeModel(reply))

    assert result.prompt_version == "generate-v4.2"
    assert result.response is not None
    sources = [
        s["citations"][0]["source_id"] for s in result.response["plan"]["options"][0]["steps"]
    ]
    assert sources == [PASSAGE_ID, CARD_ID]
    assert result.verification.plan is not None
    first, second = result.verification.plan[0].steps
    assert (first.citations[0].source, second.citations[0].source) == ("passage", "card")
    assert second.citations[0].locator == "Procedure card: Ijara nizosi"


# Verifier


def test_keeps_supported_steps_including_numbers_from_quotes_and_locators() -> None:
    reply = response(
        option(
            step("Sudga 30 kun ichida murojaat qiling.", kind="deadline"),
            step("§7 bo'yicha yozma ogohlantirishni so'rang.", PASSAGE_ID, CLAIM_QUOTE),
        )
    )

    result = verify_response(plan_request(), reply)

    assert result.plan is not None and len(result.plan[0].steps) == 2
    assert result.plan_dropped == {}


def test_a_step_with_a_number_not_in_its_quote_is_dropped() -> None:
    reply = response(
        option(
            step("Sudga 45 kun ichida murojaat qiling."),
            step("Sudga 30 kun ichida murojaat qiling."),
        )
    )

    result = verify_response(plan_request(), reply)

    assert result.plan is not None
    assert [s.text for s in result.plan[0].steps] == ["Sudga 30 kun ichida murojaat qiling."]
    assert result.plan_dropped == {"unsupported_number": 1}


def test_unsupported_steps_empty_their_option_and_the_plan() -> None:
    reply = response(option(step("Hokimiyatga boring.", quote="Hokimiyatga ariza beriladi")))

    result = verify_response(plan_request(), reply)

    assert result.plan is None
    assert result.plan_dropped == {"quote_not_found": 1, "empty_option": 1}
    assert result.outcome == "answer"


def test_a_card_that_was_not_sent_cannot_be_cited() -> None:
    reply = response(option(step("Sudga boring.")))

    result = verify_response(plan_request(cards=[]), reply)

    assert result.plan is None and result.plan_dropped["unknown_passage"] == 1


def test_claims_cannot_cite_a_procedure_card() -> None:
    claim = {
        "text": "Sudga boring.",
        "citations": [{"provision_version_id": CARD_ID, "quote": CARD_QUOTE}],
    }

    result = verify_response(plan_request(), response(claims=[claim]))

    assert result.outcome == "limited"
    assert result.dropped == {"unknown_passage": 1}


def test_no_plan_without_an_answer_but_professional_help_keeps_it() -> None:
    plan = option(step("Sudga 30 kun ichida murojaat qiling."))

    limited = verify_response(plan_request(), response(plan, abstain=True))
    flagged = verify_response(plan_request(), response(plan, risk_flags=["court"]))

    assert (limited.plan, limited.plan_dropped) == (None, {"no_answer": 1})
    assert flagged.outcome == "professional_help" and flagged.plan is not None


def test_a_plan_outside_plan_mode_is_ignored() -> None:
    request = plan_request()
    del request["procedure_cards"]

    result = verify_response(request, response(option(step("Sudga boring."))))

    assert result.plan is None and result.plan_dropped == {}


# HTTP endpoint


def test_endpoint_abstention_includes_an_empty_plan() -> None:
    request = plan_request()

    async def run() -> dict[str, Any]:
        transport = httpx.MockTransport(lambda _: httpx.Response(200, json={"choices": []}))
        async with httpx.AsyncClient(base_url="http://model.test/v1", transport=transport) as up:
            return await AsyncChatClient(up, "lab-model", "rev-1").generate_response(dict(request))

    result = asyncio.run(run())

    assert (result["follow_up"], result["plan"]) == (None, None)
    assert Draft7Validator(definition("generate", "GenerateResponse")).is_valid(result)
