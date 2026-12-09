"""A minimal client for OpenAI-compatible chat servers (LM Studio, vLLM, llama.cpp)."""

import json
import os
import re
import time
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlsplit

import httpx


@dataclass(frozen=True)
class Completion:
    """A model reply and, when the server reports them, its timing and token counts."""

    text: str
    first_token_seconds: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class Completer(Protocol):
    @property
    def model(self) -> str:
        """Model identifier, recorded as ``model_revision``."""
        ...

    def complete(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> Completion:
        """Return the model's reply, constrained to ``schema``."""
        ...


# Request fields that switch off Qwen3.5's thinking step on each server. With a JSON
# schema, LM Studio otherwise puts the reply in reasoning_content; vLLM turns
# thinking off through the chat template.
SERVER_PRESETS: dict[str, dict[str, Any]] = {
    "lmstudio": {"reasoning_effort": "none"},
    "vllm": {"chat_template_kwargs": {"enable_thinking": False}},
    "generic": {},
}
DEFAULT_SERVER = "lmstudio"


def llm_metadata(base_url: str, model: str, server: str) -> tuple[str, str]:
    """Get quantization and format from LM Studio's native /api/v1/models catalog."""
    unknown = ("unknown", "unknown")
    if server != "lmstudio":
        return unknown
    token = os.environ.get("LM_API_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        parts = urlsplit(base_url.rstrip("/"))
        path = parts.path.removesuffix("/v1") + "/api/v1/models"
        url = parts._replace(path=path, query="", fragment="").geturl()
        response = httpx.get(url, headers=headers, timeout=2.0)
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, httpx.InvalidURL, ValueError):
        return unknown
    if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
        return unknown

    matches = []
    for entry in payload["models"]:
        if not isinstance(entry, dict) or entry.get("type") != "llm":
            continue
        instances = entry.get("loaded_instances")
        loaded_ids = (
            [item.get("id") for item in instances if isinstance(item, dict)]
            if isinstance(instances, list)
            else []
        )
        if model in loaded_ids or model in (entry.get("key"), entry.get("selected_variant")):
            matches.append(entry)
    if len(matches) != 1:
        return unknown

    entry = matches[0]
    quantization = entry.get("quantization")
    name = quantization.get("name") if isinstance(quantization, dict) else None
    model_format = entry.get("format")
    return (
        name
        if isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_.+-]{1,64}", name)
        else "unknown",
        model_format if model_format in ("gguf", "mlx") else "unknown",
    )


def chat_body(
    model: str,
    server: str,
    max_tokens: int,
    messages: list[dict[str, str]],
    schema: dict[str, Any],
) -> dict[str, Any]:
    return {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
        **SERVER_PRESETS[server],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "generate_reply", "strict": True, "schema": schema},
        },
    }


@dataclass(frozen=True)
class ChatClient:
    """Streams ``POST {base_url}/chat/completions`` at temperature 0 with a JSON schema.

    Streaming separates the time to the first token (reading the prompt) from the
    time spent writing the reply, which have different fixes.
    """

    base_url: str
    model: str
    timeout: float = 60.0
    max_tokens: int = 2048
    server: str = DEFAULT_SERVER

    def __post_init__(self) -> None:
        if self.server not in SERVER_PRESETS:
            choices = ", ".join(SERVER_PRESETS)
            raise ValueError(f"unknown server preset {self.server!r}; choose one of {choices}")

    def complete(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> Completion:
        body = {
            **chat_body(self.model, self.server, self.max_tokens, messages, schema),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        request = urllib.request.Request(
            f"{self.base_url.rstrip('/')}/chat/completions",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        started = time.monotonic()
        first_token: float | None = None
        pieces: list[str] = []
        usage: dict[str, Any] = {}
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            for raw in response:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line.removeprefix("data: "))
                usage = chunk.get("usage") or usage
                for choice in chunk.get("choices") or []:
                    piece = (choice.get("delta") or {}).get("content")
                    if piece:
                        if first_token is None:
                            first_token = round(time.monotonic() - started, 3)
                        pieces.append(piece)
        return Completion(
            "".join(pieces),
            first_token_seconds=first_token,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )
