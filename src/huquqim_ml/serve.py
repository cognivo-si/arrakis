"""Private HTTP interface for Go to call Analyze and Generate."""

import json
import logging
import os
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from hmac import compare_digest
from pathlib import Path
from time import perf_counter
from typing import Any, Literal, cast
from uuid import uuid4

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
from huquqim_ml.generate.prompt import prompt_version
from huquqim_ml.generate.request import GenerateRequest
from huquqim_ml.generate.verify import VERIFIER_VERSION, Verification
from huquqim_ml.retrieval.release import ReleaseIndex, load_index

MAX_BODY_BYTES = 64 * 1024
ANALYZE_TIMEOUT_MS = 800
MAX_ANALYZE_TIMEOUT_MS = 5000
MAX_CONCURRENT_ANALYSES = 4
MAX_GENERATE_BODY_BYTES = 1024 * 1024
GENERATE_TIMEOUT_MS = 8000
MAX_GENERATE_TIMEOUT_MS = 60_000
MAX_CONCURRENT_GENERATIONS = 2
_TIMEOUT_HEADER = "x-request-timeout-ms"
# Use Uvicorn's application stream even when its access log is disabled.
_REQUEST_LOGGER = logging.getLogger("uvicorn.error.huquqim_ml")


@dataclass(frozen=True)
class _RequestResult:
    response: Response
    error_code: str | None = None
    candidate_count: int | None = None
    returned_claim_count: int | None = None
    abstained: bool | None = None
    prompt_version: str | None = None
    verification: Verification | None = None


def _error(status: int, code: str, message: str, request_id: str = "unknown") -> _RequestResult:
    headers = {"WWW-Authenticate": "Bearer"} if status == 401 else None
    return _RequestResult(
        JSONResponse(
            {"request_id": request_id, "error": {"code": code, "message": message}},
            status_code=status,
            headers=headers,
        ),
        error_code=code,
    )


def _disconnected() -> _RequestResult:
    return _RequestResult(Response(status_code=499), error_code="CLIENT_DISCONNECTED")


async def _read_body(request: Request, limit: int) -> bytearray | _RequestResult:
    body = bytearray()
    while True:
        message = await request.receive()
        if message["type"] == "http.disconnect":
            return _disconnected()
        chunk = message.get("body", b"")
        if len(body) + len(chunk) > limit:
            return _error(413, "REQUEST_TOO_LARGE", f"Request body exceeds {limit} bytes")
        body.extend(chunk)
        if not message.get("more_body", False):
            return body


def _score_request(index: ReleaseIndex, payload: dict[str, Any], request_id: str) -> _RequestResult:
    from_thread.check_cancelled()
    try:
        result = analyze(index, payload, checkpoint=from_thread.check_cancelled)
    except InvalidAnalyzeRequest:
        return _error(422, "INVALID_REQUEST", "Request does not match AnalyzeRequest", request_id)
    except ReleaseUnavailable:
        return _error(409, "RELEASE_UNAVAILABLE", "Requested release is unavailable", request_id)
    from_thread.check_cancelled()
    return _RequestResult(JSONResponse(result), candidate_count=len(result["candidates"]))


def create_app(
    index: ReleaseIndex,
    service_token: str,
    *,
    model: AsyncChatClient | None = None,
    generate_timeout_ms: int = GENERATE_TIMEOUT_MS,
    analyze_timeout_ms: int = ANALYZE_TIMEOUT_MS,
) -> FastAPI:
    """Serve a verified release, optionally with a configured model backend."""
    if not 1 <= analyze_timeout_ms <= MAX_ANALYZE_TIMEOUT_MS:
        raise ValueError(f"analyze timeout must be 1-{MAX_ANALYZE_TIMEOUT_MS} ms")
    if not 1 <= generate_timeout_ms <= MAX_GENERATE_TIMEOUT_MS:
        raise ValueError(f"generate timeout must be 1-{MAX_GENERATE_TIMEOUT_MS} ms")
    if not re.fullmatch(r"[A-Za-z0-9._~+/\-]+=*", service_token):
        raise ValueError("service token must be a nonempty ASCII bearer token")
    version = os.getenv("HUQUQIM_SETUP_VERSION", "")
    digest = os.getenv("HUQUQIM_SETUP_SHA256", "")
    if not re.fullmatch(r"[1-9][0-9]{0,18}", version) or not re.fullmatch(r"[a-f0-9]{64}", digest):
        version = digest = "unregistered"
    setup = {"setup_version": version, "setup_sha256": digest}
    try:
        from huquqim_ml.metrics import ServiceMetrics
    except ImportError:
        metrics = None
    else:
        metrics = ServiceMetrics(version, VERIFIER_VERSION)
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

    @app.get("/metrics")
    async def get_metrics(request: Request) -> Response:
        if not authorized(request):
            return _error(401, "UNAUTHORIZED", "Service credentials required").response
        if metrics is None:
            return Response(status_code=503)
        return Response(metrics.render(), media_type="text/plain; version=0.0.4")

    @app.get("/readyz")
    async def ready(request: Request) -> Response:
        if not authorized(request):
            return _error(401, "UNAUTHORIZED", "Service credentials required").response
        return JSONResponse(
            {
                **setup,
                "releases": [
                    {"release_id": index.release_id, "retrieval_revision": index.revision}
                ],
            }
        )

    async def handle_request(
        request: Request,
        slots: CapacityLimiter,
        timeout_ms: int,
        body_limit: int,
        handler: Callable[[dict[str, Any], str], Awaitable[_RequestResult]],
    ) -> _RequestResult:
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
                if isinstance(received, _RequestResult):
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
                return result if result is not None else _disconnected()
        except TimeoutError:
            return _error(503, "DEADLINE_EXCEEDED", "Request deadline exceeded", request_id)
        finally:
            slots.release()

    async def observe(
        operation: Literal["analyze", "generate"], call: Awaitable[_RequestResult]
    ) -> Response:
        started = perf_counter()
        correlation_id = uuid4().hex

        def log_result(result: _RequestResult | None, level: int) -> None:
            event: dict[str, object] = {
                **setup,
                "event": "ml_request_completed",
                "operation": operation,
                "correlation_id": correlation_id,
                "release_id": index.release_id,
                "status": result.response.status_code if result else 500,
                "error_code": result.error_code if result else "INTERNAL_ERROR",
                "duration_ms": round((perf_counter() - started) * 1000, 3),
            }
            if operation == "analyze":
                event["retrieval_revision"] = index.revision
                event["candidate_count"] = result.candidate_count if result else None
            else:
                event["prompt_version"] = result.prompt_version if result else None
                event["model_revision"] = model.revision if model else None
                event["returned_claim_count"] = result.returned_claim_count if result else None
                event["abstained"] = result.abstained if result else None
                if result is not None and result.verification is not None:
                    verified = result.verification
                    event["verifier_version"] = VERIFIER_VERSION
                    event["verification_outcome"] = verified.outcome
                    event["claim_drop_counts"] = dict(verified.dropped)
                    event["follow_up_drop_counts"] = (
                        {verified.follow_up_dropped: 1} if verified.follow_up_dropped else {}
                    )
                    event["plan_drop_counts"] = dict(verified.plan_dropped)
            if metrics is not None:
                metrics.observe(
                    operation,
                    result.response.status_code if result else 500,
                    (perf_counter() - started),
                    result,
                )
            _REQUEST_LOGGER.log(level, "%s", json.dumps(event))

        try:
            result = await call
        except Exception:
            log_result(None, logging.ERROR)
            raise
        log_result(result, logging.WARNING if result.response.status_code >= 500 else logging.INFO)
        result.response.headers["X-Setup-Version"] = setup["setup_version"]
        result.response.headers["X-ML-Request-Id"] = correlation_id
        return result.response

    async def analyze_payload(payload: dict[str, Any], request_id: str) -> _RequestResult:
        # Keep the slot until the worker exits, including on disconnect.
        return await to_thread.run_sync(_score_request, index, payload, request_id)

    async def generate_payload(payload: dict[str, Any], request_id: str) -> _RequestResult:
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
            verified = await model.generate_verified(payload)
        except httpx.TimeoutException:
            return _error(503, "DEADLINE_EXCEEDED", "Model request timed out", request_id)
        except httpx.HTTPError:
            return _error(503, "MODEL_UNAVAILABLE", "Generate backend is unavailable", request_id)
        version = prompt_version(cast(GenerateRequest, payload))
        response = verified.body
        return _RequestResult(
            JSONResponse(
                response,
                headers={"X-Prompt-Version": version, "X-Verifier-Version": VERIFIER_VERSION},
            ),
            returned_claim_count=len(response["claims"]),
            abstained=response["abstain"],
            prompt_version=version,
            verification=verified.verification,
        )

    @app.post("/internal/v1/analyze")
    async def post_analyze(request: Request) -> Response:
        return await observe(
            "analyze",
            handle_request(
                request, analyze_slots, analyze_timeout_ms, MAX_BODY_BYTES, analyze_payload
            ),
        )

    @app.post("/internal/v1/generate")
    async def post_generate(request: Request) -> Response:
        return await observe(
            "generate",
            handle_request(
                request,
                generate_slots,
                generate_timeout_ms,
                MAX_GENERATE_BODY_BYTES,
                generate_payload,
            ),
        )

    return app


def _optional_int(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return None
    if not re.fullmatch(r"[1-9][0-9]{0,5}", raw):
        raise ValueError(f"{name} must be a positive whole number")
    return int(raw)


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
        retriever=os.environ.get("HUQUQIM_RETRIEVER", "bm25"),
        model_dir=Path(model_dir)
        if (model_dir := os.environ.get("HUQUQIM_DENSE_MODEL_DIR"))
        else None,
        dense_device=os.environ.get("HUQUQIM_DENSE_DEVICE", "cpu"),
        expansion=os.environ.get("HUQUQIM_QUERY_EXPANSION", "0") == "1",
    )
    raw_timeout = os.environ.get("HUQUQIM_GENERATE_TIMEOUT_MS", str(GENERATE_TIMEOUT_MS))
    if not re.fullmatch(r"[0-9]{1,6}", raw_timeout):
        raise ValueError("generate timeout must be whole milliseconds")
    generate_timeout_ms = int(raw_timeout)
    raw_analyze = os.environ.get("HUQUQIM_ANALYZE_TIMEOUT_MS", str(ANALYZE_TIMEOUT_MS))
    if not re.fullmatch(r"[0-9]{1,6}", raw_analyze):
        raise ValueError("analyze timeout must be whole milliseconds")
    analyze_timeout_ms = int(raw_analyze)
    base_url = os.environ.get("HUQUQIM_MODEL_BASE_URL")
    if base_url is None:
        return create_app(
            index,
            token,
            generate_timeout_ms=generate_timeout_ms,
            analyze_timeout_ms=analyze_timeout_ms,
        )
    url = httpx.URL(base_url)
    if url.scheme not in ("http", "https") or not url.host:
        raise ValueError("HUQUQIM_MODEL_BASE_URL must be an absolute HTTP(S) URL")
    model = AsyncChatClient(
        httpx.AsyncClient(base_url=url, timeout=generate_timeout_ms / 1000, trust_env=False),
        os.environ["HUQUQIM_MODEL"],
        os.environ["HUQUQIM_MODEL_REVISION"],
        os.environ.get("HUQUQIM_MODEL_SERVER", "vllm"),
        max_passages=_optional_int("HUQUQIM_MAX_PASSAGES"),
        max_chars=_optional_int("HUQUQIM_MAX_PASSAGE_CHARS"),
    )
    return create_app(
        index,
        token,
        model=model,
        generate_timeout_ms=generate_timeout_ms,
        analyze_timeout_ms=analyze_timeout_ms,
    )
