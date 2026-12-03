"""Run one Generate request through a model and verify what comes back."""

import json
import time
from dataclasses import dataclass
from typing import Any

from huquqim_ml.generate.client import Completer
from huquqim_ml.generate.prompt import build_messages, prompt_version, request_reply_schema
from huquqim_ml.generate.request import GenerateRequest, is_interview, is_plan
from huquqim_ml.generate.verify import Verification, verify_response


@dataclass(frozen=True)
class Generation:
    reply_text: str
    response: dict[str, Any] | None
    verification: Verification
    model_revision: str
    prompt_version: str
    seconds: float
    first_token_seconds: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


@dataclass(frozen=True)
class Completed:
    """The model's reply mapped to a ``GenerateResponse``, before verification."""

    reply_text: str
    response: dict[str, Any] | None
    model_revision: str
    prompt_version: str
    seconds: float
    first_token_seconds: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


def complete(request: GenerateRequest, completer: Completer) -> Completed:
    """Ask the model and map its reply; None ``response`` if the reply is unusable.

    Network errors propagate; the caller decides how to degrade.
    """
    started = time.monotonic()
    schema = request_reply_schema(request)
    completion = completer.complete(build_messages(request), schema)
    seconds = round(time.monotonic() - started, 3)
    return Completed(
        completion.text,
        to_response(request, completion.text, completer.model),
        completer.model,
        prompt_version(request),
        seconds,
        first_token_seconds=completion.first_token_seconds,
        prompt_tokens=completion.prompt_tokens,
        completion_tokens=completion.completion_tokens,
    )


def verify_completed(request: GenerateRequest, completed: Completed) -> Generation:
    """Verify a completed reply against the request's passages."""
    reply = completed.reply_text if completed.response is None else completed.response
    return Generation(
        completed.reply_text,
        completed.response,
        verify_response(request, reply),
        completed.model_revision,
        completed.prompt_version,
        completed.seconds,
        first_token_seconds=completed.first_token_seconds,
        prompt_tokens=completed.prompt_tokens,
        completion_tokens=completed.completion_tokens,
    )


def generate(request: GenerateRequest, completer: Completer) -> Generation:
    """Ask the model, turn its reply into a ``GenerateResponse``, and verify it.

    Network errors propagate; the caller decides how to degrade.
    """
    return verify_completed(request, complete(request, completer))


def to_response(
    request: GenerateRequest, reply: object, model_revision: str
) -> dict[str, Any] | None:
    """Map passage numbers to IDs and add the fields the service owns; None if unusable."""
    if isinstance(reply, str):
        try:
            reply = json.loads(reply)
        except (ValueError, RecursionError):
            return None
    if not isinstance(reply, dict) or not isinstance(reply.get("claims"), list):
        return None
    ids = [p["provision_version_id"] for p in request["passages"]]
    claims = []
    for claim in reply["claims"]:
        if not isinstance(claim, dict) or not isinstance(claim.get("citations"), list):
            return None
        citations = [
            {
                "provision_version_id": _passage_id(ids, citation.get("passage")),
                "quote": citation.get("quote"),
            }
            for citation in claim["citations"]
            if isinstance(citation, dict)
        ]
        claims.append({"text": claim.get("text"), "citations": citations})
    response = {
        "request_id": request["request_id"],
        "model_revision": model_revision,
        "abstain": reply.get("abstain"),
        "claims": claims,
        "follow_up_question": reply.get("follow_up_question"),
        "risk_flags": _unique(reply.get("risk_flags")),
    }
    if is_interview(request):
        # Interview replies carry the question only in follow_up, so a client cannot show it
        # without verifying its condition quote.
        response["follow_up_question"] = None
        response["follow_up"] = _follow_up(ids, reply.get("follow_up"))
    if is_plan(request):
        sources = ids + [card["card_id"] for card in request["procedure_cards"]]
        response["plan"] = _plan(sources, reply.get("plan"))
    return response


def _plan(sources: list[str], plan: object) -> object:
    """Map each step's source number to a passage or card ID; leave malformed plans as they are."""
    if not isinstance(plan, dict) or not isinstance(plan.get("options"), list):
        return plan
    options = []
    for option in plan["options"]:
        if not isinstance(option, dict) or not isinstance(option.get("steps"), list):
            return plan
        steps = []
        for step in option["steps"]:
            if not isinstance(step, dict) or not isinstance(step.get("citations"), list):
                return plan
            citations = [
                {"source_id": _passage_id(sources, c.get("source")), "quote": c.get("quote")}
                for c in step["citations"]
                if isinstance(c, dict)
            ]
            steps.append(
                {"kind": step.get("kind"), "text": step.get("text"), "citations": citations}
            )
        options.append(
            {"title": option.get("title"), "fits_goal": option.get("fits_goal"), "steps": steps}
        )
    return {"options": options}


def _follow_up(ids: list[str], follow_up: object) -> object:
    """Map the reply's passage number to an ID; leave anything malformed to the schema check."""
    if not isinstance(follow_up, dict):
        return follow_up
    return {
        "text": follow_up.get("text"),
        "condition": {
            "provision_version_id": _passage_id(ids, follow_up.get("passage")),
            "quote": follow_up.get("quote"),
        },
        "options": follow_up.get("options"),
    }


def _unique(values: object) -> object:
    """Drop repeated flags, keeping first-seen order; leave anything else to the schema check."""
    if isinstance(values, list) and all(isinstance(value, str) for value in values):
        return list(dict.fromkeys(values))
    return values


def _passage_id(ids: list[str], number: object) -> str:
    if (
        isinstance(number, (int, float))
        and not isinstance(number, bool)
        and 1 <= number <= len(ids)
        and number == int(number)
    ):
        return ids[int(number) - 1]
    return f"invalid-passage-{number}"
