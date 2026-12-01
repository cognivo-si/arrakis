"""Private HTTP interface for Go to call Analyze and Generate."""

import json
import os
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from hmac import compare_digest
from pathlib import Path
from typing import Any

import httpx
from anyio import (
    CapacityLimiter,
    WouldBlock,
    create_task_group,
    fail_after,
    from_thread,
    to_thread,
)
from anyio.lowlevel import checkpoint
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from huquqim_ml.analyze.service import InvalidAnalyzeRequest, ReleaseUnavailable, analyze
from huquqim_ml.generate.http import REQUEST_VALIDATOR, AsyncChatClient
from huquqim_ml.generate.prompt import PROMPT_VERSION
from huquqim_ml.retrieval.release import ReleaseIndex, load_index

MAX_BODY_BYTES = 64 * 1024
ANALYZE_TIMEOUT_MS = 800
MAX_CONCURRENT_ANALYSES = 4
MAX_GENERATE_BODY_BYTES = 1024 * 1024
GENERATE_TIMEOUT_MS = 8000
MAX_CONCURRENT_GENERATIONS = 2
_TIMEOUT_HEADER = "x-request-timeout-ms"


def _error(status: int, code: str, message: str, request_id: str = "unknown") -> JSONResponse:
    headers = {"WWW-Authenticate": "Bearer"} if status == 401 else None
    return JSONResponse(
        {"request_id": request_id, "error": {"code": code, "message": message}},
        status_code=status,
        headers=headers,
    )


async def _read_body(request: Request, limit: int) -> bytearray | Response:
    body = bytearray()
    while True:
        message = await request.receive()
        if message["type"] == "http.disconnect":
            return Response(status_code=499)
        chunk = message.get("body", b"")
        if len(body) + len(chunk) > limit:
            return _error(413, "REQUEST_TOO_LARGE", f"Request body exceeds {limit} bytes")
        body.extend(chunk)
        if not message.get("more_body", False):
            return body


def _score_request(index: ReleaseIndex, payload: dict[str, Any], request_id: str) -> JSONResponse:
    from_thread.check_cancelled()
    try:
        result = analyze(index, payload, checkpoint=from_thread.check_cancelled)
    except InvalidAnalyzeRequest:
        return _error(422, "INVALID_REQUEST", "Request does not match AnalyzeRequest", request_id)
    except ReleaseUnavailable:
        return _error(409, "RELEASE_UNAVAILABLE", "Requested release is unavailable", request_id)
    from_thread.check_cancelled()
    return JSONResponse(result)


def create_app(
    index: ReleaseIndex, service_token: str, *, model: AsyncChatClient | None = None
) -> FastAPI:
    """Serve a verified release, optionally with a configured model backend."""
    if not re.fullmatch(r"[A-Za-z0-9._~+/\-]+=*", service_token):
        raise ValueError("service token must be a nonempty ASCII bearer token")
    token = service_token.encode("ascii")
    analyze_slots = CapacityLimiter(MAX_CONCURRENT_ANALYSES)
    generate_slots = CapacityLimiter(MAX_CONCURRENT_GENERATIONS)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if model is None:
            yield
        else:
            async with model.client:
                yield

    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None, lifespan=lifespan)

    def authorized(request: Request) -> bool:
        scheme, _, supplied = request.headers.get("authorization", "").partition(" ")
        return scheme.lower() == "bearer" and compare_digest(supplied.encode("utf-8"), token)

    @app.get("/readyz")
    async def ready(request: Request) -> JSONResponse:
        if not authorized(request):
            return _error(401, "UNAUTHORIZED", "Service credentials required")
        return JSONResponse(
            {"releases": [{"release_id": index.release_id, "retrieval_revision": index.revision}]}
        )

    async def handle_request(
        request: Request,
        slots: CapacityLimiter,
        timeout_ms: int,
        body_limit: int,
        handler: Callable[[dict[str, Any], str], Awaitable[JSONResponse]],
    ) -> Response:
        if not authorized(request):
            return _error(401, "UNAUTHORIZED", "Service credentials required")
        budget = request.headers.get(_TIMEOUT_HEADER, str(timeout_ms))
        if not re.fullmatch(r"[0-9]{1,10}", budget):
            return _error(422, "INVALID_REQUEST", "Expected a timeout in milliseconds")
        seconds = min(int(budget), timeout_ms) / 1000
        request_id = "unknown"
        try:
            slots.acquire_nowait()
        except WouldBlock:
            return _error(503, "OVERLOADED", "Request capacity is busy")
        try:
            with fail_after(seconds):
                received = await _read_body(request, body_limit)
                if isinstance(received, Response):
                    return received
                try:
                    payload = json.loads(received.decode("utf-8"))
                    # Reject values that cannot round-trip to interoperable UTF-8 JSON.
                    json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
                except (ValueError, RecursionError):
                    return _error(422, "INVALID_REQUEST", "Expected a JSON object")
                if not isinstance(payload, dict):
                    return _error(422, "INVALID_REQUEST", "Expected a JSON object")
                supplied_id = payload.get("request_id")
                if isinstance(supplied_id, str) and supplied_id:
                    request_id = supplied_id

                async with create_task_group() as tasks:

                    async def watch_disconnect() -> None:
                        while (await request.receive())["type"] != "http.disconnect":
                            pass
                        tasks.cancel_scope.cancel()

                    tasks.start_soon(watch_disconnect)
                    result = None
                    try:
                        result = await handler(payload, request_id)
                    finally:
                        tasks.cancel_scope.cancel()
                await checkpoint()
                return result if result is not None else Response(status_code=499)
        except TimeoutError:
            return _error(503, "DEADLINE_EXCEEDED", "Request deadline exceeded", request_id)
        finally:
            slots.release()

    async def analyze_payload(payload: dict[str, Any], request_id: str) -> JSONResponse:
        # Keep the slot until the worker exits, including on disconnect.
        return await to_thread.run_sync(_score_request, index, payload, request_id)

    async def generate_payload(payload: dict[str, Any], request_id: str) -> JSONResponse:
        if not REQUEST_VALIDATOR.is_valid(payload):
            return _error(
                422, "INVALID_REQUEST", "Request does not match GenerateRequest", request_id
            )
        if payload["release_id"] != index.release_id:
            return _error(
                409, "RELEASE_UNAVAILABLE", "Requested release is unavailable", request_id
            )
        if model is None:
            return _error(503, "MODEL_UNAVAILABLE", "Generate backend is unconfigured", request_id)
        try:
            response = await model.generate_response(payload)
        except httpx.TimeoutException:
            return _error(503, "DEADLINE_EXCEEDED", "Model request timed out", request_id)
        except httpx.HTTPError:
            return _error(503, "MODEL_UNAVAILABLE", "Generate backend is unavailable", request_id)
        return JSONResponse(response, headers={"X-Prompt-Version": PROMPT_VERSION})

    @app.post("/internal/v1/analyze")
    async def post_analyze(request: Request) -> Response:
        return await handle_request(
            request, analyze_slots, ANALYZE_TIMEOUT_MS, MAX_BODY_BYTES, analyze_payload
        )

    @app.post("/internal/v1/generate")
    async def post_generate(request: Request) -> Response:
        return await handle_request(
            request, generate_slots, GENERATE_TIMEOUT_MS, MAX_GENERATE_BODY_BYTES, generate_payload
        )

    return app


def create_app_from_env() -> FastAPI:
    """Uvicorn factory. Verify the index before advertising the release as ready."""
    directory = Path(os.environ["HUQUQIM_INDEX_DIR"])
    release_id = os.environ["HUQUQIM_RELEASE_ID"]
    token = os.environ["HUQUQIM_SERVICE_TOKEN"]
    index = load_index(
        directory,
        release_id,
        "related",
        expected_manifest_sha256=os.environ.get("HUQUQIM_INDEX_MANIFEST_SHA256"),
    )
    base_url = os.environ.get("HUQUQIM_MODEL_BASE_URL")
    if base_url is None:
        return create_app(index, token)
    url = httpx.URL(base_url)
    if url.scheme not in ("http", "https") or not url.host:
        raise ValueError("HUQUQIM_MODEL_BASE_URL must be an absolute HTTP(S) URL")
    model = AsyncChatClient(
        httpx.AsyncClient(base_url=url, timeout=GENERATE_TIMEOUT_MS / 1000, trust_env=False),
        os.environ["HUQUQIM_MODEL"],
        os.environ["HUQUQIM_MODEL_REVISION"],
        os.environ.get("HUQUQIM_MODEL_SERVER", "vllm"),
    )
    return create_app(index, token, model=model)
