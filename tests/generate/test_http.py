import asyncio
import json
import logging
from pathlib import Path
from typing import Any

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
# The shared schema fixture also includes a claim whose quote is absent from the passage.
VERIFIED_RESPONSE = RESPONSE | {"claims": RESPONSE["claims"][:1]}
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
                for claim in VERIFIED_RESPONSE["claims"]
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
                assert result.headers["X-Prompt-Version"] == "generate-v2.1"
                assert result.headers["X-Verifier-Version"] == "verifier-v2"
                correlation_ids.append(result.headers["X-ML-Request-Id"])
                assert result.json() == VERIFIED_RESPONSE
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
    assert first["returned_claim_count"] == len(VERIFIED_RESPONSE["claims"])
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
    ("keep_valid_claim", "risk"), [(True, False), (False, False), (True, True)]
)
def test_generate_drops_unsupported_claims_before_returning(
    index: ReleaseIndex, caplog: pytest.LogCaptureFixture, keep_valid_claim: bool, risk: bool
) -> None:
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    reply = json.loads(model_reply())
    reply["risk_flags"] = ["court"] if risk else []
    valid = reply["claims"][0]
    bad_text = "Dinamik sinov: 3 oy."
    bad = valid | {"text": bad_text}
    reply["claims"] = [bad, *reply["claims"]] if keep_valid_claim else [bad]

    async def run() -> httpx.Response:
        transport = httpx.MockTransport(
            lambda _: httpx.Response(
                200, json={"choices": [{"message": {"content": json.dumps(reply)}}]}
            )
        )
        async with httpx.AsyncClient(
            base_url="http://model.test/v1", transport=transport
        ) as upstream:
            model = AsyncChatClient(upstream, "lab-model", RESPONSE["model_revision"])
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=serve.create_app(index, TOKEN, model=model)),
                base_url="http://ml.test",
                headers={"Authorization": f"Bearer {TOKEN}"},
            ) as client:
                return await client.post(ENDPOINT, json=REQUEST)

    response = asyncio.run(run())
    assert response.status_code == 200
    body = response.json()
    assert body["claims"] == (VERIFIED_RESPONSE["claims"] if keep_valid_claim else [])
    assert body["risk_flags"] == reply["risk_flags"]
    assert body["abstain"] is (not keep_valid_claim)
    Draft7Validator(definition("generate", "GenerateResponse")).validate(body)
    event = json.loads(caplog.records[-1].getMessage())
    assert event["claim_drop_counts"] == {"unsupported_number": 1}
    assert event["verification_outcome"] == (
        "professional_help" if risk else "answer" if keep_valid_claim else "limited"
    )
    assert bad_text not in caplog.text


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


def test_invalid_filtered_response_falls_back_to_abstention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from huquqim_ml.generate import http

    def invalid(response: dict[str, Any], result: object) -> dict[str, Any]:
        return response | {"claims": "invalid"}

    monkeypatch.setattr(http, "_filter_response", invalid)

    async def run() -> None:
        transport = httpx.MockTransport(
            lambda _: httpx.Response(
                200, json={"choices": [{"message": {"content": model_reply()}}]}
            )
        )
        async with httpx.AsyncClient(
            base_url="http://model.test/v1", transport=transport
        ) as upstream:
            result = await AsyncChatClient(upstream, "model", "revision").generate_verified(REQUEST)
        assert result.body["abstain"] is True
        assert result.body["claims"] == []
        assert result.verification.outcome == "limited"
        Draft7Validator(definition("generate", "GenerateResponse")).validate(result.body)

    asyncio.run(run())


def test_metrics_are_authenticated_and_use_bounded_labels(index: ReleaseIndex) -> None:
    async def run() -> None:
        upstream_transport = httpx.MockTransport(
            lambda _: httpx.Response(
                200, json={"choices": [{"message": {"content": model_reply()}}]}
            )
        )
        async with httpx.AsyncClient(
            base_url="http://model.test/v1", transport=upstream_transport
        ) as upstream:
            app = serve.create_app(index, TOKEN, model=AsyncChatClient(upstream, "model", "rev"))
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://ml.test"
            ) as client:
                assert (await client.get("/metrics")).status_code == 401
                response = await client.post(
                    ENDPOINT, json=REQUEST, headers={"Authorization": f"Bearer {TOKEN}"}
                )
                assert response.status_code == 200
                metrics = await client.get("/metrics", headers={"Authorization": f"Bearer {TOKEN}"})
                assert metrics.status_code == 200
                assert (
                    'huquqim_requests_total{endpoint="generate",'
                    'setup_version="unregistered",status="200"} 1.0' in metrics.text
                )
                assert (
                    'huquqim_claims_total{result="kept",setup_version="unregistered"} 1.0'
                    in metrics.text
                )
                assert REQUEST["question"] not in metrics.text
                assert RESPONSE["claims"][0]["text"] not in metrics.text

    asyncio.run(run())


@pytest.mark.parametrize("model_abstains", [False, True])
def test_follow_up_without_claims_is_a_question_not_an_abstention(
    index: ReleaseIndex, model_abstains: bool
) -> None:
    reply = json.loads(model_reply()) | {
        "abstain": model_abstains,
        "claims": [],
        "follow_up_question": "Telefonni doʻkondan oldingizmi yoki shaxsdan?",
    }

    async def run() -> httpx.Response:
        transport = httpx.MockTransport(
            lambda _: httpx.Response(
                200, json={"choices": [{"message": {"content": json.dumps(reply)}}]}
            )
        )
        async with httpx.AsyncClient(
            base_url="http://model.test/v1", transport=transport
        ) as upstream:
            model = AsyncChatClient(upstream, "lab-model", RESPONSE["model_revision"])
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=serve.create_app(index, TOKEN, model=model)),
                base_url="http://ml.test",
                headers={"Authorization": f"Bearer {TOKEN}"},
            ) as client:
                return await client.post(ENDPOINT, json=REQUEST)

    body = asyncio.run(run()).json()
    Draft7Validator(definition("generate", "GenerateResponse")).validate(body)
    assert body["claims"] == []
    assert body["follow_up_question"] == reply["follow_up_question"]
    # Whether or not the model also set abstain, a question with no claims is asked.
    assert body["abstain"] is False


def test_follow_up_with_a_risk_flag_still_goes_to_a_professional(index: ReleaseIndex) -> None:
    reply = json.loads(model_reply()) | {
        "abstain": True,
        "claims": [],
        "follow_up_question": "Sud qachon?",
        "risk_flags": ["court"],
    }

    async def run() -> httpx.Response:
        transport = httpx.MockTransport(
            lambda _: httpx.Response(
                200, json={"choices": [{"message": {"content": json.dumps(reply)}}]}
            )
        )
        async with httpx.AsyncClient(
            base_url="http://model.test/v1", transport=transport
        ) as upstream:
            model = AsyncChatClient(upstream, "lab-model", RESPONSE["model_revision"])
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=serve.create_app(index, TOKEN, model=model)),
                base_url="http://ml.test",
                headers={"Authorization": f"Bearer {TOKEN}"},
            ) as client:
                return await client.post(ENDPOINT, json=REQUEST)

    body = asyncio.run(run()).json()
    assert body["abstain"] is True
    assert body["risk_flags"] == ["court"]
