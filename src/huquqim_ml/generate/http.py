"""Cancelable model calls and wire responses for the private Generate endpoint."""

import json
from dataclasses import dataclass
from typing import Any, cast

import httpx
from jsonschema import Draft7Validator

from huquqim_ml.contracts import definition
from huquqim_ml.generate.client import SERVER_PRESETS, chat_body
from huquqim_ml.generate.prompt import build_messages, request_reply_schema
from huquqim_ml.generate.request import GenerateRequest, is_interview, is_plan
from huquqim_ml.generate.service import to_response
from huquqim_ml.generate.verify import Verification, verify_response

_MAX_MODEL_RESPONSE_BYTES = 256 * 1024

# Go normally sends 1–8 passages. The endpoint also accepts an empty list so it
# can degrade to the abstention required by M4 without contacting the model.
_request_schema = definition("generate", "GenerateRequest")
_request_schema["definitions"]["GenerateRequest"]["properties"]["passages"]["minItems"] = 0
REQUEST_VALIDATOR = Draft7Validator(_request_schema)
_RESPONSE_VALIDATOR = Draft7Validator(definition("generate", "GenerateResponse"))


@dataclass(frozen=True)
class VerifiedResponse:
    body: dict[str, Any]
    verification: Verification


def _filter_response(response: dict[str, Any], result: Verification) -> dict[str, Any]:
    """Select the original wire fields kept by the verifier without reconstructing their text."""
    # A reply that only asks for a missing fact (no claims, no risk, a follow-up) is a question,
    # not a refusal, even when the model also set abstain ("I can't answer yet"): keep abstain
    # false so the caller asks it. A question states no law, so nothing unverified is shown.
    # Claims that the verifier dropped still turn the reply into an abstention.
    asks_only = (
        not response["claims"]
        and not result.risk_flags
        and bool((result.follow_up_question or "").strip())
    )
    filtered = response | {
        "claims": [response["claims"][i] for i in result.claim_indices],
        "abstain": (response["abstain"] or result.outcome == "limited") and not asks_only,
    }
    if "follow_up" in filtered:
        follow_up = response["follow_up"]
        filtered["follow_up"] = None
        if result.follow_up is not None:
            options: dict[str, str] = {}
            for option in follow_up["options"]:
                options.setdefault(option.strip(), option)
            filtered["follow_up"] = follow_up | {
                "options": [options[option] for option in result.follow_up.options],
            }
    if "plan" in filtered:
        plan_options = (response["plan"] or {}).get("options", [])
        plan = [
            plan_options[i] | {"steps": [plan_options[i]["steps"][j] for j in steps]}
            for i, steps in result.plan_indices
        ]
        filtered["plan"] = {"options": plan} if plan else None
    return filtered


def _limit_passages(
    payload: dict[str, Any], max_passages: int | None, max_chars: int | None
) -> dict[str, Any]:
    """Keep the first ``max_passages`` passages and cut each text to ``max_chars`` characters."""
    if max_passages is None and max_chars is None:
        return payload
    passages = payload["passages"][:max_passages]
    if max_chars is not None:
        passages = [p | {"text": p["text"][:max_chars]} for p in passages]
    return payload | {"passages": passages}


@dataclass(frozen=True)
class AsyncChatClient:
    client: httpx.AsyncClient
    model: str
    revision: str
    server: str = "vllm"
    # Optional limits on the evidence sent to the model, for slow hardware. Claims still quote
    # the (shortened) passages exactly, so every quote is also a quote of the full text.
    max_passages: int | None = None
    max_chars: int | None = None

    def __post_init__(self) -> None:
        if not self.model.strip() or not self.revision.strip():
            raise ValueError("a model name and pinned revision are required")
        if self.server not in SERVER_PRESETS:
            raise ValueError(f"unknown server preset: {self.server}")

    async def _complete(self, request: GenerateRequest, schema: dict[str, Any]) -> object:
        payload = chat_body(
            self.model,
            self.server,
            2048,
            build_messages(request),
            schema,
        )
        async with self.client.stream(
            "POST",
            "chat/completions",
            json=payload | {"stream": False},
            headers={"Accept-Encoding": "identity"},
        ) as response:
            response.raise_for_status()
            if response.headers.get("Content-Encoding", "identity") != "identity":
                return None
            body = bytearray()
            async for chunk in response.aiter_bytes():
                if len(body) + len(chunk) > _MAX_MODEL_RESPONSE_BYTES:
                    return None
                body.extend(chunk)
        try:
            return json.loads(json.loads(body)["choices"][0]["message"]["content"])
        except (ValueError, KeyError, IndexError, TypeError, RecursionError):
            return None

    async def generate_response(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Return a verified wire response after the caller validates the request."""
        return (await self.generate_verified(payload)).body

    async def generate_verified(self, payload: dict[str, Any]) -> VerifiedResponse:
        """Return the wire response and its verifier outcome for request logging."""
        request = cast(GenerateRequest, _limit_passages(payload, self.max_passages, self.max_chars))
        if request["passages"]:
            schema = request_reply_schema(request)
            reply = await self._complete(request, schema)
            response = (
                to_response(request, reply, self.revision)
                if Draft7Validator(schema).is_valid(reply)
                else None
            )
            result = verify_response(request, response if response is not None else "")
            if response is not None and result.invalid is None:
                filtered = _filter_response(response, result)
                try:
                    if not _RESPONSE_VALIDATOR.is_valid(filtered):
                        raise ValueError("invalid filtered response")
                    json.dumps(filtered, ensure_ascii=False).encode("utf-8")
                except (UnicodeEncodeError, ValueError):
                    pass
                else:
                    return VerifiedResponse(filtered, result)
        abstention: dict[str, Any] = {
            "request_id": request["request_id"],
            "model_revision": self.revision,
            "abstain": True,
            "claims": [],
            "follow_up_question": None,
            "risk_flags": [],
        }
        if is_interview(request):
            abstention["follow_up"] = None
        if is_plan(request):
            abstention["plan"] = None
        return VerifiedResponse(abstention, Verification("limited", abstained=True))
