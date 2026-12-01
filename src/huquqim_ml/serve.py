"""Private HTTP interface for Go to call Analyze against a loaded release."""

import json
import os
import re
from hmac import compare_digest
from pathlib import Path
from typing import Any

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
from huquqim_ml.retrieval.release import ReleaseIndex, load_index

MAX_BODY_BYTES = 64 * 1024
ANALYZE_TIMEOUT_MS = 800
MAX_CONCURRENT_ANALYSES = 4
_TIMEOUT_HEADER = "x-request-timeout-ms"


def _error(status: int, code: str, message: str, request_id: str = "unknown") -> JSONResponse:
    headers = {"WWW-Authenticate": "Bearer"} if status == 401 else None
    return JSONResponse(
        {"request_id": request_id, "error": {"code": code, "message": message}},
        status_code=status,
        headers=headers,
    )


async def _read_body(request: Request) -> bytearray | Response:
    body = bytearray()
    while True:
        message = await request.receive()
        if message["type"] == "http.disconnect":
            return Response(status_code=499)
        chunk = message.get("body", b"")
        if len(body) + len(chunk) > MAX_BODY_BYTES:
            return _error(413, "REQUEST_TOO_LARGE", "Analyze body exceeds 64 KiB")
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


def create_app(index: ReleaseIndex, service_token: str) -> FastAPI:
    """Serve a verified release under a shared service credential."""
    if not re.fullmatch(r"[A-Za-z0-9._~+/\-]+=*", service_token):
        raise ValueError("service token must be a nonempty ASCII bearer token")
    token = service_token.encode("ascii")
    slots = CapacityLimiter(MAX_CONCURRENT_ANALYSES)
    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)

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

    @app.post("/internal/v1/analyze")
    async def post_analyze(request: Request) -> Response:
        if not authorized(request):
            return _error(401, "UNAUTHORIZED", "Service credentials required")
        budget = request.headers.get(_TIMEOUT_HEADER, str(ANALYZE_TIMEOUT_MS))
        if not re.fullmatch(r"[0-9]{1,10}", budget):
            return _error(422, "INVALID_REQUEST", "Expected a timeout in milliseconds")
        seconds = min(int(budget), ANALYZE_TIMEOUT_MS) / 1000
        request_id = "unknown"
        try:
            slots.acquire_nowait()
        except WouldBlock:
            return _error(503, "OVERLOADED", "Analyze capacity is busy")
        try:
            with fail_after(seconds):
                received = await _read_body(request)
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
                        # Keep the slot until the worker exits, including on disconnect.
                        result = await to_thread.run_sync(
                            _score_request, index, payload, request_id
                        )
                    finally:
                        tasks.cancel_scope.cancel()
                await checkpoint()
                return result if result is not None else Response(status_code=499)
        except TimeoutError:
            return _error(503, "DEADLINE_EXCEEDED", "Analyze deadline exceeded", request_id)
        finally:
            slots.release()

    return app


def create_app_from_env() -> FastAPI:
    """Uvicorn factory. Verify the index before advertising the release as ready."""
    directory = Path(os.environ["HUQUQIM_INDEX_DIR"])
    release_id = os.environ["HUQUQIM_RELEASE_ID"]
    token = os.environ["HUQUQIM_SERVICE_TOKEN"]
    return create_app(load_index(directory, release_id, "related"), token)
