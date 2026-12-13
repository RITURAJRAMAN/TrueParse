"""Local single-user API facade. The parser runs only in supervised job processes."""

import errno
import sqlite3
import tempfile
from contextlib import asynccontextmanager
from importlib.metadata import version
from pathlib import Path

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from .config import ExportSpec, ParseConfig
from .exceptions import BackendPolicyError, IdempotencyConflictError, InputError, QueueFullError
from .exporters import render
from .ir import Document
from .jobs import JobStore, JobWorker
from .limits import (
    DEFAULT_JOB_TIMEOUT,
    DEFAULT_PENDING_JOBS,
    DEFAULT_WORKER_MEMORY_MB,
    MAX_BATCH_BYTES,
    MAX_BATCH_DOCUMENTS,
    MAX_CONCURRENT_UPLOADS,
    MAX_REQUEST_BYTES,
)
from .models import ModelManager


class BodyLimit:
    """Bound total multipart bytes before the framework creates more upload spools."""

    def __init__(self, app, limit=MAX_REQUEST_BYTES, max_uploads=MAX_CONCURRENT_UPLOADS):
        self.app, self.limit = app, limit
        self.max_uploads, self.active_uploads = max_uploads, 0

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in {"POST", "PUT", "PATCH"}:
            return await self.app(scope, receive, send)
        path = scope.get("path", "").removeprefix(scope.get("root_path", "")).rstrip("/")
        is_upload = scope["method"] == "POST" and path in {"/v1/jobs", "/v1/batches"}
        # No await between checking and reserving: admission is atomic on the ASGI loop.
        if is_upload and self.active_uploads >= self.max_uploads:
            return await JSONResponse(
                {"detail": "Concurrent upload limit reached."},
                status_code=429,
                headers={"Retry-After": "1"},
            )(scope, receive, send)
        if is_upload:
            self.active_uploads += 1
        try:
            await self.consume(scope, receive, send)
        finally:
            if is_upload:
                self.active_uploads -= 1

    async def consume(self, scope, receive, send):
        spool = tempfile.SpooledTemporaryFile(max_size=1024 * 1024)
        try:
            total = 0
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                data = message.get("body", b"")
                total += len(data)
                if total > self.limit:
                    response = JSONResponse({"detail": "Request exceeds 65 MiB."}, status_code=413)
                    return await response(scope, receive, send)
                await run_in_threadpool(spool.write, data)
                if not message.get("more_body", False):
                    break
            await run_in_threadpool(spool.seek, 0)
            sent = 0

            async def replay():
                nonlocal sent
                if sent >= total:
                    return {"type": "http.request", "body": b"", "more_body": False}
                chunk = await run_in_threadpool(spool.read, 65536)
                sent += len(chunk)
                return {"type": "http.request", "body": chunk, "more_body": sent < total}

            await self.app(scope, replay, send)
        finally:
            await run_in_threadpool(spool.close)


def create_app(
    data_dir: str | Path = ".trueparse",
    *,
    start_worker: bool = True,
    job_timeout: float = DEFAULT_JOB_TIMEOUT,
    enabled_modes=("native",),
    cache_dir=None,
    device="auto",
    offline=False,
    worker_memory_mb=DEFAULT_WORKER_MEMORY_MB,
    max_pending_jobs=DEFAULT_PENDING_JOBS,
) -> FastAPI:
    store = JobStore(data_dir, enabled_modes=enabled_modes, max_pending_jobs=max_pending_jobs)
    manager = ModelManager(cache_dir, device=device, offline=offline)
    worker = JobWorker(
        store,
        timeout=job_timeout,
        cache_dir=cache_dir,
        device=device,
        max_memory_mb=worker_memory_mb,
    )

    @asynccontextmanager
    async def lifespan(app):
        for mode in sorted(store.enabled_modes):
            await run_in_threadpool(manager.prepare, mode)
        if start_worker:
            worker.start()
        try:
            yield
        finally:
            if start_worker:
                worker.stop()

    app = FastAPI(
        title="TrueParse",
        version=version("trueparse"),
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
    )
    app.add_middleware(BodyLimit)
    app.state.store = store
    app.state.worker = worker

    @app.exception_handler(KeyError)
    async def missing(request, error):
        return JSONResponse({"detail": "Job or batch not found."}, status_code=404)

    def public(job):
        return {
            key: job[key]
            for key in ("id", "batch_id", "name", "state", "created", "attempt", "error", "mode")
        }

    def public_batch(batch):
        return {**batch, "jobs": [public(job) for job in batch["jobs"]]}

    def options_config(options):
        try:
            config = ParseConfig.model_validate_json(options)
        except ValidationError:
            raise HTTPException(422, "Invalid ParseConfig options.") from None
        defaults = ParseConfig()
        if config.max_file_bytes > defaults.max_file_bytes or config.max_pages > defaults.max_pages:
            raise HTTPException(422, "Options cannot exceed server limits.")
        return config

    async def submit(files, options, batch, mode, idempotency_key):
        config = options_config(options)
        if not 1 <= len(files) <= MAX_BATCH_DOCUMENTS:
            raise HTTPException(422, "Submit between 1 and 20 files.")
        inputs, total = [], 0
        try:
            if start_worker and (not worker.thread or not worker.thread.is_alive()):
                raise HTTPException(503, "Job coordinator is not running.")
            try:
                config.validate_for_mode(mode)
            except ValueError as error:
                raise HTTPException(422, str(error)) from None
            for file in files:
                data = await file.read(config.max_file_bytes + 1)
                total += len(data)
                if len(data) > config.max_file_bytes or total > MAX_BATCH_BYTES:
                    raise HTTPException(413, "Upload exceeds configured limits.")
                inputs.append((file.filename or "document.pdf", data))
            try:
                return await run_in_threadpool(
                    store.submit,
                    inputs,
                    config,
                    batch=batch,
                    mode=mode,
                    idempotency_key=idempotency_key,
                )
            except QueueFullError as error:
                raise HTTPException(429, str(error), headers={"Retry-After": "1"}) from None
            except IdempotencyConflictError as error:
                raise HTTPException(409, str(error)) from None
            except OSError as error:
                raise HTTPException(
                    507 if error.errno == errno.ENOSPC else 503,
                    "Cannot write job storage; check the configured directory, space and permissions.",
                ) from None
            except sqlite3.OperationalError:
                raise HTTPException(
                    503,
                    "Job database unavailable; check storage and retry.",
                    headers={"Retry-After": "1"},
                ) from None
            except (InputError, BackendPolicyError) as error:
                raise HTTPException(422, str(error)) from None
        finally:
            for file in files:
                await file.close()

    @app.get("/health/live")
    def live():
        return {"status": "alive"}

    @app.get("/health/ready")
    def ready():
        if not worker.thread or not worker.thread.is_alive():
            raise HTTPException(503, "Job coordinator is not running.")
        return {"status": "ready"}

    @app.get("/v1/capabilities")
    def capabilities():
        return {
            "api_version": "v1",
            "ir_version": "0.3.0",
            "ir_versions": ["0.1.0", "0.2.0", "0.3.0"],
            "mode_schemas": {
                mode: "0.3.0" if mode in {"docling", "paddleocr", "glmocr"} else "0.2.0"
                for mode in sorted(store.enabled_modes)
            },
            "native_text": True,
            "ocr": bool(store.enabled_modes & {"glmocr", "paddleocr", "docling"}),
            "tables": True,
            "table_strategies": ["off", "ruled"],
            "table_limitations": [
                "native ruled grids only",
                "header roles are conservative heuristics",
            ],
            "table_header_strategies": ["off", "conservative"],
            "background_jobs": True,
            "batches": True,
            "formats": ["json", "markdown"],
            "json_views": ["layout", "structured", "text"],
            "max_batch_documents": MAX_BATCH_DOCUMENTS,
            "max_pending_jobs": store.max_pending_jobs,
            "idempotent_submission": True,
            "max_file_bytes": ParseConfig().max_file_bytes,
            "enabled_modes": sorted(store.enabled_modes),
            "default_mode": "native",
        }

    @app.post("/v1/jobs", status_code=202)
    async def create_job(
        file: UploadFile = File(...),
        options: str = Form("{}"),
        mode: str = Form("native"),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ):
        return public(await submit([file], options, False, mode, idempotency_key))

    @app.get("/v1/jobs/{job_id}")
    def get_job(job_id: str):
        return public(store.get(job_id))

    def result_document(job_id):
        try:
            return Document.model_validate(store.result(job_id))
        except ValueError:
            raise HTTPException(409, "Result is not available.") from None

    @app.get("/v1/jobs/{job_id}/result")
    def result(job_id: str):
        return result_document(job_id)

    @app.get("/v1/jobs/{job_id}/export")
    def export(job_id: str, format: str = "json", view: str | None = None):
        try:
            spec = ExportSpec(format=format, view=view)
        except ValidationError:
            raise HTTPException(422, "Unsupported export format.") from None
        media_type = {"json": "application/json", "markdown": "text/markdown"}
        return Response(render(result_document(job_id), spec), media_type=media_type[spec.format])

    @app.post("/v1/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        return public(store.cancel(job_id))

    @app.post("/v1/batches", status_code=202)
    async def create_batch(
        files: list[UploadFile] = File(...),
        options: str = Form("{}"),
        mode: str = Form("native"),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ):
        return public_batch(await submit(files, options, True, mode, idempotency_key))

    @app.get("/v1/batches/{batch_id}")
    def get_batch(batch_id: str):
        return public_batch(store.batch(batch_id))

    @app.post("/v1/batches/{batch_id}/cancel")
    def cancel_batch(batch_id: str):
        return public_batch(store.cancel_batch(batch_id))

    return app
