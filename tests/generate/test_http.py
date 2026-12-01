import asyncio
import json
import logging
from pathlib import Path

import httpx
import pytest
from jsonschema import Draft7Validator

from huquqim_ml import serve
from huquqim_ml.contracts import definition
from huquqim_ml.generate.http import AsyncChatClient
from huquqim_ml.retrieval.release import ReleaseIndex, build_indexes, load_index

FIXTURES = Path(__file__).parents[1] / "fixtures"
FIXTURE = json.loads((FIXTURES / "generate_example.json").read_bytes())
REQUEST = FIXTURE["request"]
RESPONSE = FIXTURE["response"]
TOKEN = "fixture-service-token"
ENDPOINT = "/internal/v1/generate"


@pytest.fixture
def index(tmp_path: Path) -> ReleaseIndex:
    directory = tmp_path / "index"
    build_indexes(FIXTURES / "release", directory)
    return load_index(directory, REQUEST["release_id"], "related")


def model_reply() -> str:
    return json.dumps(
        {
            "abstain": RESPONSE["abstain"],
            "claims": [
                {
                    "text": claim["text"],
                    "citations": [
                        {"passage": 1, "quote": citation["quote"]}
                        for citation in claim["citations"]
                    ],
                }
                for claim in RESPONSE["claims"]
            ],
            "follow_up_question": RESPONSE["follow_up_question"],
            "risk_flags": RESPONSE["risk_flags"],
        }
    )


def test_generate_preserves_wire_contract_and_skips_model_for_empty_evidence(
    index: ReleaseIndex, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    calls: list[httpx.Request] = []
    correlation_ids: list[str] = []

    def complete(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) > 1:
            return httpx.Response(503)
        return httpx.Response(200, json={"choices": [{"message": {"content": model_reply()}}]})

    async def run() -> None:
        transport = httpx.MockTransport(complete)
        async with httpx.AsyncClient(
            base_url="http://model.test/v1", transport=transport
        ) as upstream:
            model = AsyncChatClient(upstream, "lab-model", RESPONSE["model_revision"])
            app = serve.create_app(index, TOKEN, model=model)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://ml.test",
                headers={"Authorization": f"Bearer {TOKEN}"},
            ) as client:
                result = await client.post(ENDPOINT, json=REQUEST)
                assert result.status_code == 200
                assert result.headers["X-Prompt-Version"] == "generate-v2"
                correlation_ids.append(result.headers["X-ML-Request-Id"])
                assert result.json() == RESPONSE
                Draft7Validator(definition("generate", "GenerateResponse")).validate(result.json())
                (call,) = calls
                assert call.url.path == "/v1/chat/completions"
                body = json.loads(call.content)
                assert body["model"] == "lab-model"
                assert body["temperature"] == 0
                assert body["response_format"]["json_schema"]["strict"]
                assert body["chat_template_kwargs"] == {"enable_thinking": False}
                assert REQUEST["passages"][0]["text"] in body["messages"][-1]["content"]

                result = await client.post(ENDPOINT, json=REQUEST | {"passages": []})
                assert result.status_code == 200
                assert result.json() == RESPONSE | {"abstain": True, "claims": []}
                result = await client.post(ENDPOINT, json=REQUEST | {"passages": "invalid"})
                assert result.status_code == 422
                result = await client.post(ENDPOINT, json=REQUEST | {"release_id": "different"})
                assert result.status_code == 409
                result = await client.post(
                    ENDPOINT, json=REQUEST, headers={"Authorization": "Bearer wrong"}
                )
                assert result.status_code == 401
                assert len(calls) == 1
                unavailable = await client.post(ENDPOINT, json=REQUEST)
                assert unavailable.status_code == 503
                assert unavailable.json()["error"]["code"] == "MODEL_UNAVAILABLE"

    asyncio.run(run())

    events = [
        json.loads(record.getMessage())
        for record in caplog.records
        if record.name == "uvicorn.error.huquqim_ml"
    ]
    assert [event["status"] for event in events] == [200, 200, 422, 409, 401, 503]
    first, empty = events[:2]
    assert [first["correlation_id"]] == correlation_ids
    assert first["returned_claim_count"] == len(RESPONSE["claims"])
    assert first["abstained"] is False
    assert empty["abstained"] is True and empty["returned_claim_count"] == 0
    assert events[-1]["error_code"] == "MODEL_UNAVAILABLE"
    for marker in (
        REQUEST["question"],
        REQUEST["request_id"],
        RESPONSE["claims"][0]["text"],
        TOKEN,
    ):
        assert marker not in caplog.text


@pytest.mark.parametrize(
    "reply",
    [
        "broken JSON",
        '{"claims":[42]}',
        '{"claims":[{"citations":42}]}',
        model_reply().replace('"passage": 1', '"passage": 9'),
    ],
)
def test_malformed_model_output_abstains(index: ReleaseIndex, reply: str) -> None:
    def complete(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": reply}}]})

    async def run() -> None:
        async with httpx.AsyncClient(
            base_url="http://model.test/v1", transport=httpx.MockTransport(complete)
        ) as upstream:
            app = serve.create_app(index, TOKEN, model=AsyncChatClient(upstream, "model", "rev"))
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://ml.test",
                headers={"Authorization": f"Bearer {TOKEN}"},
            ) as client:
                result = await client.post(ENDPOINT, json=REQUEST)
                assert result.status_code == 200
                assert result.json() == RESPONSE | {
                    "model_revision": "rev",
                    "abstain": True,
                    "claims": [],
                }

    asyncio.run(run())


def test_generate_deadline_cancels_upstream_and_frees_capacity(
    index: ReleaseIndex, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(serve, "MAX_CONCURRENT_GENERATIONS", 1)

    async def run() -> None:
        started = asyncio.Event()
        exited = asyncio.Event()

        async def complete(_: httpx.Request) -> httpx.Response:
            try:
                started.set()
                await asyncio.Future[None]()
            finally:
                exited.set()
            raise AssertionError("the model call should be canceled")

        async with httpx.AsyncClient(
            base_url="http://model.test/v1", transport=httpx.MockTransport(complete)
        ) as upstream:
            app = serve.create_app(index, TOKEN, model=AsyncChatClient(upstream, "model", "rev"))
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://ml.test",
                headers={"Authorization": f"Bearer {TOKEN}"},
            ) as client:
                held = asyncio.create_task(
                    client.post(ENDPOINT, json=REQUEST, headers={"X-Request-Timeout-Ms": "250"})
                )
                await asyncio.wait_for(started.wait(), 2)
                overloaded = await client.post(ENDPOINT, json=REQUEST)
                assert overloaded.status_code == 503
                assert overloaded.json()["error"]["code"] == "OVERLOADED"
                expired = await asyncio.wait_for(held, 2)
                assert expired.status_code == 503
                assert expired.json()["error"]["code"] == "DEADLINE_EXCEEDED"
                assert exited.is_set()
                result = await client.post(ENDPOINT, json=REQUEST | {"passages": []})
                assert result.status_code == 200

    asyncio.run(run())
