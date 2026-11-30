"""A minimal client for OpenAI-compatible chat servers (LM Studio, vLLM, llama.cpp)."""

import json
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol


class Completer(Protocol):
    @property
    def model(self) -> str:
        """Model identifier, recorded as ``model_revision``."""
        ...

    def complete(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> str:
        """Return the model's reply text, constrained to ``schema``."""
        ...


@dataclass(frozen=True)
class ChatClient:
    """Calls ``POST {base_url}/chat/completions`` at temperature 0 with a JSON schema."""

    base_url: str
    model: str
    timeout: float = 60.0
    max_tokens: int = 2048

    def complete(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> str:
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            # Without this, Qwen3.5 in LM Studio puts the reply in reasoning_content.
            "reasoning_effort": "none",
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "generate_reply", "strict": True, "schema": schema},
            },
        }
        request = urllib.request.Request(
            f"{self.base_url.rstrip('/')}/chat/completions",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            reply = json.load(response)
        content: str | None = reply["choices"][0]["message"].get("content")
        return content or ""
