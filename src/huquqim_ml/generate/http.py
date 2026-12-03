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

_MAX_MODEL_RESPONSE_BYTES = 256 * 1024

# Go normally sends 1–8 passages. The endpoint also accepts an empty list so it
# can degrade to the abstention required by M4 without contacting the model.
_request_schema = definition("generate", "GenerateRequest")
_request_schema["definitions"]["GenerateRequest"]["properties"]["passages"]["minItems"] = 0
REQUEST_VALIDATOR = Draft7Validator(_request_schema)
_RESPONSE_VALIDATOR = Draft7Validator(definition("generate", "GenerateResponse"))


@dataclass(frozen=True)
class AsyncChatClient:
    client: httpx.AsyncClient
    model: str
    revision: str
    server: str = "vllm"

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
        """Return a schema-valid result after the caller validates the request."""
        request = cast(GenerateRequest, payload)
        if request["passages"]:
            schema = request_reply_schema(request)
            reply = await self._complete(request, schema)
            response = (
                to_response(request, reply, self.revision)
                if Draft7Validator(schema).is_valid(reply)
                else None
            )
            if response is not None and _RESPONSE_VALIDATOR.is_valid(response):
                try:
                    json.dumps(response, ensure_ascii=False).encode("utf-8")
                except UnicodeEncodeError:
                    pass
                else:
                    return response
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
        return abstention
