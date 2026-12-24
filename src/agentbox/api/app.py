"""Single owner API. Without the real backends the runtime fails closed."""

from __future__ import annotations

import asyncio
import hmac
import os
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from typing import Annotated, Any
from uuid import uuid4

from fastapi import Depends, FastAPI, Form, Header, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.exceptions import HTTPException

from agentbox.config import Settings
from agentbox.datasets import validate_dataset
from agentbox.errors import BoxError
from agentbox.logging import event
from agentbox.queue.streams import TaskQueue, valid_event_id
from agentbox.runtime.sandbox import normalize_path
from agentbox.runtime.session_manager import SessionManager

from .schemas import Execute, NewSession, Task
from .sse import aggregate, sse


def tenant_for(request: Request) -> str:
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() == "bearer" and token and token.isascii():
        for key, tenant in request.app.state.config.api_keys.items():
            if hmac.compare_digest(key, token):
                return tenant
    raise BoxError("UNAUTHORIZED", "Valid bearer token required", 401)


Tenant = Annotated[str, Depends(tenant_for)]


def error_response(code: str, message: str, status: int) -> JSONResponse:
    return JSONResponse(
        {"error": {"code": code, "message": message}},
        status_code=status,
        headers={"Retry-After": "1"} if status == 429 else None,
    )


async def read_file(file: UploadFile, limit: int) -> bytes:
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise BoxError("FILE_TOO_LARGE", "Upload exceeds byte limit", 413)
    if not data:
        raise BoxError("EMPTY_FILE", "No input data")
    return data


def save_dataset(root: Path, tenant: str, path: str, data: bytes) -> None:
    validate_dataset(path, data)
    base = root.resolve()
    folder = base / tenant
    if folder.is_symlink() or folder.resolve().parent != base:
        raise BoxError("INVALID_PATH", "Invalid dataset root")
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / path
    tmp = folder / ("." + uuid4().hex + ".part")
    try:
        with tmp.open("xb") as f:
            f.write(data)
        if os.name == "nt":
            # Windows rename is no-replace and works without hard-link permission.
            tmp.rename(dest)
        else:
            dest.hardlink_to(tmp)
    except FileExistsError as exc:
        raise BoxError("FILE_EXISTS", "Use a new input name", 409) from exc
    finally:
        tmp.unlink(missing_ok=True)


def create_app(
    settings: Settings | None = None, *, manager: Any = None, queue: Any = None
) -> FastAPI:
    cfg = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        redis = None
        if manager is not None:
            yield
            return
        from redis.asyncio import Redis

        if not cfg.api_keys:
            raise RuntimeError("Set existing AGENTBOX_API_KEYS before starting")
        redis = Redis.from_url(cfg.redis_url, decode_responses=True, socket_connect_timeout=4)
        runtime = SessionManager(cfg, redis)
        q = TaskQueue(cfg, redis)
        try:
            await redis.ping()
            await q.start()
            await runtime.start()
            app.state.manager = runtime
            app.state.queue = q
            app.state.redis = redis
            yield
        finally:
            try:
                await runtime.shutdown()
            finally:
                await redis.aclose()

    app = FastAPI(title="AgentBox local", lifespan=lifespan)
    app.state.config = cfg
    app.state.manager = manager
    app.state.queue = queue
    app.state.redis = None

    @app.exception_handler(BoxError)
    async def failed(request: Request, exc: BoxError) -> JSONResponse:
        return error_response(exc.code, exc.message, exc.status)

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        return error_response("INVALID_REQUEST", "Check request fields", 422)

    @app.exception_handler(HTTPException)
    async def http(request: Request, exc: HTTPException) -> JSONResponse:
        return error_response(
            "NOT_FOUND" if exc.status_code == 404 else "INVALID_REQUEST",
            "Invalid route or request",
            exc.status_code,
        )

    @app.exception_handler(Exception)
    async def internal(request: Request, exc: Exception) -> JSONResponse:
        event("request_error", reason=type(exc).__name__)
        return error_response("INTERNAL", "Unexpected runtime error", 500)

    @app.middleware("http")
    async def audit(request: Request, call_next: Any) -> Response:
        trace = uuid4().hex
        if request.method == "POST":
            raw = request.headers.get("content-length", "")
            # Refuse unbounded multipart bodies before the framework can spool them.
            if request.url.path == "/v1/datasets" or request.url.path.endswith("/files"):
                if not raw or "transfer-encoding" in request.headers:
                    return error_response("LENGTH_REQUIRED", "Send a fixed-length upload", 411)
            if raw and (
                not raw.isdecimal() or len(raw) > 15 or int(raw) > cfg.max_file_bytes + 262144
            ):
                return error_response("FILE_TOO_LARGE", "Request too large", 413)
        response = await call_next(request)
        response.headers["X-Trace-ID"] = trace
        event(
            "http",
            trace_id=trace,
            session_id=request.path_params.get("sid"),
            task_id=request.path_params.get("tid"),
            status=response.status_code,
            method=request.method,
        )
        return response

    @app.get("/healthz")
    async def health() -> dict[str, bool]:
        return {"up": True}

    @app.get("/readyz")
    async def ready() -> Response:
        try:
            ok = bool(await app.state.manager.ready() and await app.state.redis.ping())
        except Exception:
            ok = False
        return JSONResponse({"ready": ok}, status_code=200 if ok else 503)

    @app.get("/metrics")
    async def metrics() -> Response:
        if app.state.queue:
            await app.state.queue.refresh_depth()
        return Response(generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})

    root = "/v1/sessions"

    @app.post(root, status_code=201)
    async def new(tenant: Tenant, body: NewSession = NewSession()) -> dict[str, Any]:
        return await app.state.manager.create(tenant, body.template, body.idle_ttl_s)

    @app.get(root + "/{sid}")
    async def state(tenant: Tenant, sid: str) -> dict[str, Any]:
        return await app.state.manager.get(tenant, sid)

    @app.delete(root + "/{sid}", status_code=204)
    async def delete(tenant: Tenant, sid: str) -> Response:
        await app.state.manager.close(tenant, sid)
        return Response(status_code=204)

    @app.post(root + "/{sid}/execute")
    async def execute(tenant: Tenant, sid: str, body: Execute) -> Response:
        if body.timeout_s and body.timeout_s > cfg.max_exec_timeout_s:
            raise BoxError("INVALID_TIMEOUT", "Timeout too large")
        stream = app.state.manager.stream(tenant, sid, body.code, body.timeout_s)
        if not body.stream:
            async with aclosing(stream):
                return JSONResponse(await aggregate(stream))
        first = await anext(stream)

        async def events() -> AsyncIterator[tuple[str, str, dict[str, Any]]]:
            async with aclosing(stream):
                yield "", first["type"], first
                try:
                    async for item in stream:
                        yield "", item["type"], item
                except BoxError as exc:
                    yield "", "error", {"type": "error", "code": exc.code, "message": exc.message}

        return sse(events())

    @app.post(root + "/{sid}/interrupt")
    async def interrupt(tenant: Tenant, sid: str) -> Any:
        return await app.state.manager.interrupt(tenant, sid)

    @app.post(root + "/{sid}/restart")
    async def restart(tenant: Tenant, sid: str) -> Any:
        return await app.state.manager.restart(tenant, sid)

    @app.get(root + "/{sid}/variables")
    async def inspect(tenant: Tenant, sid: str) -> Any:
        return await app.state.manager.inspect_vars(tenant, sid)

    @app.post(root + "/{sid}/files")
    async def upload(tenant: Tenant, sid: str, file: UploadFile, path: str = Form(...)) -> Any:
        normalize_path(path)
        return await app.state.manager.upload(
            tenant, sid, path, await read_file(file, cfg.max_file_bytes)
        )

    @app.get(root + "/{sid}/files")
    async def download(tenant: Tenant, sid: str, path: str) -> Response:
        normalize_path(path)
        return Response(
            await app.state.manager.download(tenant, sid, path),
            media_type="application/octet-stream",
        )

    @app.get(root + "/{sid}/files/list")
    async def listing(tenant: Tenant, sid: str, dir: str = ".") -> Any:
        return await app.state.manager.list_files(tenant, sid, dir)

    @app.post("/v1/datasets", status_code=201)
    async def dataset(tenant: Tenant, file: UploadFile, path: str = Form(...)) -> dict[str, Any]:
        data = await read_file(file, cfg.max_file_bytes)
        await asyncio.to_thread(save_dataset, cfg.data_dir, tenant, path, data)
        return {"path": path, "size": len(data)}

    @app.post("/v1/tasks", status_code=202)
    async def submit(
        tenant: Tenant, body: Task, idempotency_key: Annotated[str | None, Header()] = None
    ) -> dict[str, Any]:
        if (body.payload.max_steps or 1) > cfg.max_steps:
            raise BoxError("INVALID_TASK", "Step budget exceeded")
        if body.payload.model and body.payload.model != cfg.llm_model:
            raise BoxError("INVALID_TASK", "Model not configured")
        return await app.state.queue.submit(
            tenant, body.model_dump(exclude_none=True), idempotency_key
        )

    @app.get("/v1/tasks/{tid}")
    async def task(tenant: Tenant, tid: str) -> Any:
        return await app.state.queue.get(tenant, tid)

    @app.get("/v1/tasks/{tid}/events")
    async def replay(
        tenant: Tenant, tid: str, last_event_id: Annotated[str, Header()] = "0-0"
    ) -> Response:
        cursor = valid_event_id(last_event_id)
        await app.state.queue.get(tenant, tid)
        return sse(app.state.queue.events(tenant, tid, cursor))

    return app


app = create_app()
