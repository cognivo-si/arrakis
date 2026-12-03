import asyncio
import json
import logging
import shutil
import time
from collections.abc import Callable, MutableMapping
from pathlib import Path
from typing import Any

import pytest
from anyio import from_thread
from fastapi import FastAPI
from jsonschema import Draft7Validator

from huquqim_ml import serve
from huquqim_ml.cli import main
from huquqim_ml.common.io import json_line, sha256_hex
from huquqim_ml.contracts import definition
from huquqim_ml.retrieval import Bm25Index
from huquqim_ml.retrieval.bm25 import Hit
from huquqim_ml.retrieval.dense import BGE_SPEC
from huquqim_ml.retrieval.release import ReleaseIndex, build_indexes, load_index
from tests.retrieval.test_dense import PURCHASE, FakeEncoder

FIXTURES = Path(__file__).parents[1] / "fixtures"
RELEASE = "fixture-2026-01"
TOKEN = "fixture-service-token"


@pytest.fixture
def evidence_release(tmp_path: Path) -> Path:
    release = tmp_path / "release"
    shutil.copytree(FIXTURES / "release", release)
    related = release / "related_corpus.jsonl"
    source = related.read_bytes()
    text = "SINTETIK MATN. Sinov qoidasi."
    purchase = json.loads(source) | {
        "provision_version_id": "lexuz:-4704:uz_latn:0:13",
        "official_act_id": "-4704",
        "act_title": "Sinov xarid qoidasi",
        "article_locator": "13-modda",
        "source_text": text,
        "source_text_sha256": sha256_hex(text.encode()),
        "source_url": "https://example.invalid/fixture/scoped-purchase",
    }
    related.write_bytes(source + json_line(purchase))
    manifest_path = release / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    entry = next(item for item in manifest["files"] if item["path"] == related.name)
    entry.update(rows=2, sha256=sha256_hex(related.read_bytes()))
    manifest_path.write_bytes(json_line(manifest))
    return release


@pytest.fixture
def index_directory(tmp_path: Path, evidence_release: Path) -> Path:
    directory = tmp_path / "index"
    build_indexes(evidence_release, directory)
    return directory


@pytest.fixture
def index(index_directory: Path) -> ReleaseIndex:
    return load_index(index_directory, RELEASE, "related")


async def exchange(
    app: FastAPI,
    body: bytes = b"",
    *,
    path: str = "/internal/v1/analyze",
    token: str = TOKEN,
    timeout: str | None = None,
    disconnect: asyncio.Event | None = None,
) -> tuple[int, Any]:
    headers = [(b"authorization", f"Bearer {token}".encode())]
    if timeout is not None:
        headers.append((b"x-request-timeout-ms", timeout.encode()))
    incoming = iter([{"type": "http.request", "body": body, "more_body": False}])
    sent: list[MutableMapping[str, Any]] = []

    async def receive() -> dict[str, Any]:
        message = next(incoming, None)
        if message is not None:
            return message
        await (disconnect if disconnect is not None else asyncio.Event()).wait()
        return {"type": "http.disconnect"}

    async def send(message: MutableMapping[str, Any]) -> None:
        sent.append(message)

    await app(
        {
            "type": "http",
            "method": "GET" if path == "/readyz" else "POST",
            "path": path,
            "headers": headers,
            "query_string": b"",
        },
        receive,
        send,
    )
    content = b"".join(message["body"] for message in sent[1:])
    return sent[0]["status"], json.loads(content) if content else None


@pytest.fixture
def request_fixture() -> dict[str, Any]:
    fixtures = json.loads((FIXTURES / "analyze_examples.json").read_bytes())
    request: dict[str, Any] = fixtures["ml_example"]["request"]
    return request


def test_serves_contract_and_reports_loaded_release(
    index_directory: Path,
    index: ReleaseIndex,
    request_fixture: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    monkeypatch.setenv("HUQUQIM_INDEX_DIR", str(index_directory))
    monkeypatch.setenv("HUQUQIM_RELEASE_ID", RELEASE)
    monkeypatch.setenv("HUQUQIM_SERVICE_TOKEN", TOKEN)
    app = serve.create_app_from_env()

    async def run() -> None:
        code, body = await exchange(app, json.dumps(request_fixture).encode())
        assert code == 200
        Draft7Validator(definition("analyze", "AnalyzeResponse")).validate(body)
        assert body["journey"] == body["domain"] == "purchase"
        assert body["request_id"] == request_fixture["request_id"]
        assert body["release_id"] == RELEASE
        assert body["mentions"] == body["candidates"] == []

        question = "🙂 to‘lov muddati: 2026-01-20. Fixture housing act §7"
        payload = request_fixture | {
            "request_id": "sensitive-request-marker",
            "question": question,
            "facts": [],
            "locale": "ru",
        }
        code, body = await exchange(app, json.dumps(payload).encode())
        assert code == 200
        (mention,) = body["mentions"]
        assert (mention["field"], mention["value"]) == ("payment_due_date", "2026-01-20")
        assert question[mention["start"] : mention["end"]] == "2026-01-20"
        assert body["candidates"][0]["provision_version_id"] == "fixture-P3-v1"

        assert await exchange(app, path="/readyz") == (
            200,
            {
                "setup_version": "unregistered",
                "setup_sha256": "unregistered",
                "releases": [{"release_id": RELEASE, "retrieval_revision": index.revision}],
            },
        )

    asyncio.run(run())

    events = [
        json.loads(record.getMessage())
        for record in caplog.records
        if record.name == "uvicorn.error.huquqim_ml"
    ]
    assert [event["candidate_count"] for event in events] == [0, 1]
    assert all(event["status"] == 200 and event["operation"] == "analyze" for event in events)
    assert all(event["duration_ms"] >= 0 and event["release_id"] == RELEASE for event in events)
    assert len({event["correlation_id"] for event in events}) == 2
    for marker in ("sensitive-request-marker", "2026-01-20", "fixture-P3-v1", TOKEN):
        assert marker not in caplog.text


def test_analyze_returns_no_candidates_from_an_empty_release(
    index: ReleaseIndex, request_fixture: dict[str, Any]
) -> None:
    empty = ReleaseIndex(index.release_id, index.revision, ranker=None)
    app = serve.create_app(empty, TOKEN)

    status, body = asyncio.run(exchange(app, json.dumps(request_fixture).encode()))

    assert status == 200
    Draft7Validator(definition("analyze", "AnalyzeResponse")).validate(body)
    assert body["journey"] == "purchase"
    assert body["candidates"] == []


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_analyze_serves_dense_modes_on_the_same_contract(
    mode: str,
    tmp_path: Path,
    evidence_release: Path,
    request_fixture: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeEncoder()
    monkeypatch.setattr("huquqim_ml.cli.BgeEncoder", lambda *args: fake)
    monkeypatch.setattr("huquqim_ml.retrieval.release.BgeEncoder", lambda *args: fake)
    model = tmp_path / "model"
    output = tmp_path / "index"
    main(["build-index", str(evidence_release), str(output), "--dense", str(model)])
    monkeypatch.setenv("HUQUQIM_INDEX_DIR", str(output))
    monkeypatch.setenv("HUQUQIM_RELEASE_ID", RELEASE)
    monkeypatch.setenv("HUQUQIM_SERVICE_TOKEN", TOKEN)
    monkeypatch.setenv("HUQUQIM_RETRIEVER", mode)
    monkeypatch.setenv("HUQUQIM_DENSE_MODEL_DIR", str(model))
    app = serve.create_app_from_env()

    status, body = asyncio.run(exchange(app, json.dumps(request_fixture).encode()))

    assert status == 200
    Draft7Validator(definition("analyze", "AnalyzeResponse")).validate(body)
    assert body["journey"] == "purchase"
    assert body["retrieval_revision"].startswith(mode + "-")
    assert BGE_SPEC.revision in body["retrieval_revision"]
    assert [hit["provision_version_id"] for hit in body["candidates"]] == [PURCHASE]
    wages = request_fixture | {"question": "Ish haqim qachon beriladi?"}
    status, empty = asyncio.run(exchange(app, json.dumps(wages).encode()))
    assert status == 200
    assert empty["candidates"] == []


def test_analyze_returns_empty_candidates_when_detected_act_is_absent(
    index: ReleaseIndex, request_fixture: dict[str, Any]
) -> None:
    app = serve.create_app(index, TOKEN)
    payload = request_fixture | {"question": "Ish haqim qachon beriladi?"}

    status, body = asyncio.run(exchange(app, json.dumps(payload).encode()))

    assert status == 200
    Draft7Validator(definition("analyze", "AnalyzeResponse")).validate(body)
    assert body["release_id"] == RELEASE
    assert body["journey"] == "wages"
    assert body["candidates"] == []


def test_rejects_invalid_requests_without_echoing_question(
    index: ReleaseIndex, request_fixture: dict[str, Any]
) -> None:
    app = serve.create_app(index, TOKEN)

    async def run() -> None:
        request = json.dumps(request_fixture).encode()
        assert (await exchange(app, request, token="wrong"))[0] == 401
        assert (await exchange(app, b"x" * (serve.MAX_BODY_BYTES + 1)))[0] == 413
        assert (await exchange(app, b'{"question":"\\ud800"}'))[0] == 422
        assert (await exchange(app, b'{"top_k":1e400}'))[0] == 422
        assert (await exchange(app, request, timeout="-1"))[0] == 422
        code, body = await exchange(app, json.dumps(request_fixture | {"top_k": 21}).encode())
        assert code == 422
        assert body["request_id"] == request_fixture["request_id"]
        assert body["error"]["code"] == "INVALID_REQUEST"
        assert request_fixture["question"] not in body["error"]["message"]
        code, body = await exchange(
            app, json.dumps(request_fixture | {"release_id": "absent"}).encode()
        )
        assert code == 409
        assert body["error"]["code"] == "RELEASE_UNAVAILABLE"

    asyncio.run(run())


def test_cancellation_releases_capacity(
    index: ReleaseIndex,
    request_fixture: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    monkeypatch.setattr(serve, "MAX_CONCURRENT_ANALYSES", 1)
    app = serve.create_app(index, TOKEN)
    raw = json.dumps(request_fixture).encode()
    original = Bm25Index.search

    async def run() -> None:
        started = asyncio.Event()
        disconnect = asyncio.Event()

        def held_search(
            self: Bm25Index,
            query: str,
            top_k: int,
            *,
            round_scores: bool,
            checkpoint: Callable[[], None] | None,
            input_locale: str | None = None,
            journey: str | None = None,
        ) -> list[Hit]:
            assert checkpoint is not None
            assert input_locale is None
            assert journey == "purchase"
            from_thread.run_sync(started.set)
            while True:
                checkpoint()
                time.sleep(0.001)

        monkeypatch.setattr(Bm25Index, "search", held_search)
        held = asyncio.create_task(exchange(app, raw, disconnect=disconnect))
        await asyncio.wait_for(started.wait(), timeout=1)
        code, body = await exchange(app, raw)
        assert code == 503
        assert body["error"]["code"] == "OVERLOADED"
        disconnect.set()
        assert (await asyncio.wait_for(held, timeout=1))[0] == 499

        code, body = await exchange(app, raw, timeout="30")
        assert code == 503
        assert body["error"]["code"] == "DEADLINE_EXCEEDED"
        monkeypatch.setattr(Bm25Index, "search", original)
        assert (await exchange(app, raw))[0] == 200

    asyncio.run(run())

    events = [
        json.loads(record.getMessage())
        for record in caplog.records
        if record.name == "uvicorn.error.huquqim_ml"
    ]
    assert [(event["status"], event["error_code"]) for event in events] == [
        (503, "OVERLOADED"),
        (499, "CLIENT_DISCONNECTED"),
        (503, "DEADLINE_EXCEEDED"),
        (200, None),
    ]


def test_unexpected_failure_logs_only_the_error_code(
    index: ReleaseIndex,
    request_fixture: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def broken_search(*args: Any, **kwargs: Any) -> list[Hit]:
        raise RuntimeError("sensitive exception detail")

    monkeypatch.setattr(Bm25Index, "search", broken_search)
    app = serve.create_app(index, TOKEN)
    with pytest.raises(ExceptionGroup):
        asyncio.run(exchange(app, json.dumps(request_fixture).encode()))

    (record,) = [record for record in caplog.records if record.name == "uvicorn.error.huquqim_ml"]
    event = json.loads(record.getMessage())
    assert record.levelno == logging.ERROR
    assert event["status"] == 500 and event["error_code"] == "INTERNAL_ERROR"
    assert event["candidate_count"] is None
    assert "sensitive exception detail" not in caplog.text


@pytest.mark.parametrize("value", ["0", "60001", "abc", "8.5"])
def test_env_rejects_bad_generate_timeout(
    index_directory: Path, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("HUQUQIM_INDEX_DIR", str(index_directory))
    monkeypatch.setenv("HUQUQIM_RELEASE_ID", RELEASE)
    monkeypatch.setenv("HUQUQIM_SERVICE_TOKEN", TOKEN)
    monkeypatch.setenv("HUQUQIM_GENERATE_TIMEOUT_MS", value)
    with pytest.raises(ValueError, match="(?i)generate timeout"):
        serve.create_app_from_env()


def test_env_accepts_longer_generate_timeout(
    index_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HUQUQIM_INDEX_DIR", str(index_directory))
    monkeypatch.setenv("HUQUQIM_RELEASE_ID", RELEASE)
    monkeypatch.setenv("HUQUQIM_SERVICE_TOKEN", TOKEN)
    monkeypatch.setenv("HUQUQIM_GENERATE_TIMEOUT_MS", "60000")
    assert serve.create_app_from_env() is not None


@pytest.mark.parametrize("value", ["0", "5001", "x"])
def test_env_rejects_bad_analyze_timeout(
    index_directory: Path, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("HUQUQIM_INDEX_DIR", str(index_directory))
    monkeypatch.setenv("HUQUQIM_RELEASE_ID", RELEASE)
    monkeypatch.setenv("HUQUQIM_SERVICE_TOKEN", TOKEN)
    monkeypatch.setenv("HUQUQIM_ANALYZE_TIMEOUT_MS", value)
    with pytest.raises(ValueError, match="analyze timeout"):
        serve.create_app_from_env()


def test_env_turns_on_query_expansion_and_names_it_in_the_revision(
    index_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from huquqim_ml.retrieval.glossary import GLOSSARY_VERSION

    plain = load_index(index_directory, RELEASE, "related")
    expanded = load_index(index_directory, RELEASE, "related", expansion=True)
    assert not plain.expansion and expanded.expansion
    assert expanded.revision == f"{plain.revision}-{GLOSSARY_VERSION}"
    monkeypatch.setenv("HUQUQIM_INDEX_DIR", str(index_directory))
    monkeypatch.setenv("HUQUQIM_RELEASE_ID", RELEASE)
    monkeypatch.setenv("HUQUQIM_SERVICE_TOKEN", TOKEN)
    monkeypatch.setenv("HUQUQIM_QUERY_EXPANSION", "1")
    assert serve.create_app_from_env() is not None
