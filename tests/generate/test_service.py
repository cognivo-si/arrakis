import json
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, cast

import pytest
from jsonschema import Draft7Validator

from huquqim_ml.generate import (
    ChatClient,
    Completion,
    GenerateRequest,
    build_messages,
    generate,
    reply_schema,
)

FIXTURE = json.loads(
    (Path(__file__).parent.parent / "fixtures" / "generate_example.json").read_text("utf-8")
)
REQUEST = cast(GenerateRequest, FIXTURE["request"])
GOOD_QUOTE = "ijarachini kamida bir oy oldin yozma ogohlantiradi"


@dataclass
class FakeModel:
    reply: str
    model: str = "fake-llm-1"
    calls: list[tuple[list[dict[str, str]], dict[str, Any]]] = field(default_factory=list)

    def complete(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> Completion:
        self.calls.append((messages, schema))
        return Completion(self.reply)


def reply(*citations: tuple[int, str], **changes: Any) -> str:
    body: dict[str, Any] = {
        "abstain": False,
        "claims": [
            {
                "text": "Sinov da'vosi.",
                "citations": [{"passage": n, "quote": q} for n, q in citations],
            }
        ],
        "follow_up_question": None,
        "risk_flags": [],
    }
    return json.dumps(body | changes, ensure_ascii=False)


def test_prompt_numbers_passages_and_keeps_their_exact_text() -> None:
    messages = build_messages(REQUEST)

    assert messages[0]["role"] == "system"
    assert "Uzbek (Latin script)" in messages[0]["content"]
    user = messages[-1]["content"]
    assert REQUEST["question"] in user
    assert "[1]\nSource: Fixture housing act, Fixture §7\nText: " in user
    assert REQUEST["passages"][0]["text"] in user


def test_prompt_includes_earlier_turns_in_order() -> None:
    request: GenerateRequest = {
        **REQUEST,
        "history": [
            {"role": "user", "text": "Salom"},
            {"role": "assistant", "text": "Savolingiz?"},
        ],
    }

    roles = [m["role"] for m in build_messages(request)]
    assert roles == ["system", "user", "assistant", "user"]


def test_reply_schema_is_valid_and_limits_passage_numbers() -> None:
    schema = reply_schema(3)
    Draft7Validator.check_schema(schema)
    validator = Draft7Validator(schema)

    assert validator.is_valid(json.loads(reply((3, GOOD_QUOTE))))
    assert not validator.is_valid(json.loads(reply((4, GOOD_QUOTE))))
    assert "$ref" not in json.dumps(schema)


def test_maps_passage_numbers_to_ids_and_verifies() -> None:
    model = FakeModel(reply((1, GOOD_QUOTE)))

    result = generate(REQUEST, model)

    assert result.verification.outcome == "answer"
    assert result.response is not None
    assert result.response["request_id"] == REQUEST["request_id"]
    assert result.response["model_revision"] == "fake-llm-1"
    assert result.response["claims"][0]["citations"][0]["provision_version_id"] == "fixture-P3-v1"
    assert result.prompt_version == "generate-v2.1"
    assert len(model.calls) == 1


@pytest.mark.parametrize("number", [0, 2, True, "1"])
def test_an_invented_passage_number_fails_verification(number: Any) -> None:
    body = json.loads(reply((1, GOOD_QUOTE)))
    body["claims"][0]["citations"][0]["passage"] = number

    result = generate(REQUEST, FakeModel(json.dumps(body)))

    assert result.verification.outcome == "limited"
    assert result.verification.dropped == {"unknown_passage": 1}


def test_repeated_risk_flags_are_merged() -> None:
    result = generate(REQUEST, FakeModel(reply((1, GOOD_QUOTE), risk_flags=["court", "court"])))

    assert result.verification.outcome == "professional_help"
    assert result.verification.risk_flags == ("court",)


@pytest.mark.parametrize(
    ("text", "invalid"),
    [("", "invalid_json"), ("not json", "invalid_json"), ('{"claims": "x"}', "schema")],
)
def test_unusable_replies_count_as_abstention(text: str, invalid: str) -> None:
    result = generate(REQUEST, FakeModel(text))

    assert result.response is None
    assert (result.verification.outcome, result.verification.invalid) == ("limited", invalid)


@pytest.fixture
def chat_server() -> Iterator[tuple[str, list[dict[str, Any]]]]:
    received: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            received.append(
                {
                    "path": self.path,
                    "body": json.loads(self.rfile.read(int(self.headers["Content-Length"]))),
                }
            )
            # Stream the reply in two pieces, then usage, as OpenAI-compatible servers do.
            text = reply((1, GOOD_QUOTE))
            chunks = [
                {"choices": [{"delta": {"role": "assistant"}}]},
                {"choices": [{"delta": {"content": text[:20]}}]},
                {"choices": [{"delta": {"content": text[20:]}}]},
                {"choices": [], "usage": {"prompt_tokens": 321, "completion_tokens": 45}},
            ]
            payload = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(payload.encode())

        def log_message(self, *args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/v1", received
    server.shutdown()


def test_chat_client_sends_a_deterministic_schema_constrained_request(
    chat_server: tuple[str, list[dict[str, Any]]],
) -> None:
    base_url, received = chat_server

    result = generate(REQUEST, ChatClient(base_url, "qwen/qwen3.5-9b", timeout=5))

    assert result.verification.outcome == "answer"
    (call,) = received
    assert call["path"] == "/v1/chat/completions"
    body = call["body"]
    assert (body["model"], body["temperature"], body["reasoning_effort"]) == (
        "qwen/qwen3.5-9b",
        0,
        "none",
    )
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["schema"] == reply_schema(1)


def test_chat_client_streams_and_reports_tokens_and_first_token_time(
    chat_server: tuple[str, list[dict[str, Any]]],
) -> None:
    base_url, received = chat_server

    result = generate(REQUEST, ChatClient(base_url, "qwen/qwen3.5-9b", timeout=5))

    assert received[0]["body"]["stream"] is True
    assert received[0]["body"]["stream_options"] == {"include_usage": True}
    assert (result.prompt_tokens, result.completion_tokens) == (321, 45)
    assert result.first_token_seconds is not None
    assert 0 <= result.first_token_seconds <= result.seconds


@pytest.mark.parametrize(
    ("server", "present", "absent"),
    [
        ("lmstudio", {"reasoning_effort": "none"}, "chat_template_kwargs"),
        ("vllm", {"chat_template_kwargs": {"enable_thinking": False}}, "reasoning_effort"),
        ("generic", {}, "reasoning_effort"),
    ],
)
def test_server_preset_sets_how_thinking_is_turned_off(
    chat_server: tuple[str, list[dict[str, Any]]],
    server: str,
    present: dict[str, Any],
    absent: str,
) -> None:
    base_url, received = chat_server

    result = generate(REQUEST, ChatClient(base_url, "qwen", timeout=5, server=server))

    body = received[0]["body"]
    assert result.verification.outcome == "answer"
    assert {key: body[key] for key in present} == present
    assert absent not in body
    assert body["temperature"] == 0 and body["response_format"]["type"] == "json_schema"


def test_unknown_server_preset_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown server preset 'ollama'"):
        ChatClient("http://127.0.0.1:9/v1", "qwen", server="ollama")
