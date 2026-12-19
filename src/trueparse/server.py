"""Local single-user API facade. The parser runs only in supervised job processes."""

import errno
import sqlite3
import tempfile
from contextlib import asynccontextmanager
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from .config import DEFAULT_AUTO_OCR_MAX_PAGES, EXPORT_MEDIA_TYPES, ExportSpec, ParseConfig
from .exceptions import (
    BackendPolicyError,
    ExportError,
    IdempotencyConflictError,
    InputError,
    QueueFullError,
    ResultExpiredError,
    StorageLimitError,
)
from .exporters import iter_export, render, render_workbook
from .ir import SCHEMA_VERSION, Document
from .jobs import JobStore, JobWorker
from .limits import (
    DEFAULT_FILE_BYTES,
    DEFAULT_JOB_TIMEOUT,
    DEFAULT_PAGES,
    DEFAULT_PENDING_JOBS,
    DEFAULT_WORKER_MEMORY_MB,
    MAX_BATCH_BYTES,
    MAX_BATCH_DOCUMENTS,
    MAX_CONCURRENT_UPLOADS,
    MAX_REQUEST_BYTES,
)
from .models import ModelManager
from .storage import checked_path


class BodyLimit:
    """Bound total multipart bytes before the framework creates more upload spools."""

    def __init__(
        self, app, limit=MAX_REQUEST_BYTES, max_uploads=MAX_CONCURRENT_UPLOADS, spool_dir=None
    ):
        self.app, self.limit = app, limit
        self.max_uploads, self.active_uploads = max_uploads, 0
        self.spool_dir = spool_dir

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
        spool = tempfile.SpooledTemporaryFile(max_size=1024 * 1024, dir=self.spool_dir)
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
    max_storage_bytes=None,
    max_result_bytes=None,
    retention_seconds=None,
    worker_cpu_seconds=None,
    enable_metrics=False,
) -> FastAPI:
    store = JobStore(
        data_dir,
        enabled_modes=enabled_modes,
        max_pending_jobs=max_pending_jobs,
        max_storage_bytes=max_storage_bytes,
        max_result_bytes=max_result_bytes,
        retention_seconds=retention_seconds,
    )
    manager = ModelManager(cache_dir, device=device, offline=offline)
    worker = JobWorker(
        store,
        timeout=job_timeout,
        cache_dir=cache_dir,
        device=device,
        max_memory_mb=worker_memory_mb,
        max_cpu_seconds=worker_cpu_seconds,
    )
    spool_dir = store.root / ".uploads"
    spool_dir.mkdir(mode=0o700, exist_ok=True)
    checked_path(spool_dir, directory=True).chmod(0o700)

    @asynccontextmanager
    async def lifespan(app):
        for mode in sorted(store.enabled_modes):
            if mode != "auto":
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
    app.add_middleware(BodyLimit, spool_dir=spool_dir)
    app.state.store = store
    app.state.worker = worker

    @app.exception_handler(HTTPException)
    async def http_error(request, error):
        codes = {
            404: "NOT_FOUND",
            409: "CONFLICT",
            410: "RESULT_EXPIRED",
            413: "UPLOAD_TOO_LARGE",
            422: "INVALID_REQUEST",
            429: "QUEUE_LIMIT",
            503: "UNAVAILABLE",
            507: "STORAGE_LIMIT",
        }
        return JSONResponse(
            {
                "detail": error.detail,
                "error": {
                    "code": codes.get(error.status_code, "HTTP_ERROR"),
                    "message": error.detail,
                    "retryable": error.status_code in (429, 503),
                },
            },
            status_code=error.status_code,
            headers=error.headers,
        )

    @app.exception_handler(KeyError)
    async def missing(request, error):
        return await http_error(request, HTTPException(404, "Job or batch not found."))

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
        if (
            config.max_file_bytes > DEFAULT_FILE_BYTES
            or config.max_pages > DEFAULT_PAGES
            or config.auto_ocr_max_pages > DEFAULT_AUTO_OCR_MAX_PAGES
            or config.render_max_pixels > ParseConfig.model_fields["render_max_pixels"].default
        ):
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
            except InputError as error:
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
            except StorageLimitError as error:
                raise HTTPException(507, str(error)) from None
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
        try:
            with store.connect() as db:
                db.execute("SELECT id FROM jobs LIMIT 1").fetchone()
        except (OSError, sqlite3.Error):
            raise HTTPException(503, "Job storage is unavailable.") from None
        return {"status": "ready"}

    if enable_metrics:

        @app.get("/metrics")
        def metrics():
            try:
                counts = store.state_counts()
            except (OSError, sqlite3.Error):
                raise HTTPException(503, "Job storage is unavailable.") from None
            samples = "".join(
                f'trueparse_jobs{{state="{state}"}} {count}\n' for state, count in counts.items()
            )
            return Response(
                "# TYPE trueparse_jobs gauge\n" + samples,
                media_type="text/plain; version=0.0.4",
            )

    @app.get("/v1/capabilities")
    def capabilities():
        return {
            "api_version": "v1",
            "ir_version": SCHEMA_VERSION,
            "ir_versions": ["0.1.0", "0.2.0", "0.3.0", SCHEMA_VERSION],
            "mode_schemas": {mode: SCHEMA_VERSION for mode in sorted(store.enabled_modes)},
            "native_text": True,
            "ocr": bool(store.enabled_modes & {"glmocr", "paddleocr", "docling", "auto"}),
            "tables": True,
            "table_strategies": ["off", "ruled", "auto"],
            "table_limitations": [
                "borderless detection is opt-in and limited to aligned label-and-value rows",
                "header roles are conservative heuristics",
            ],
            "table_header_strategies": ["off", "conservative"],
            "background_jobs": True,
            "batches": True,
            "formats": [
                format
                for format in EXPORT_MEDIA_TYPES
                if format != "xlsx" or find_spec("openpyxl") is not None
            ],
            "json_views": ["layout", "structured", "text"],
            "max_batch_documents": MAX_BATCH_DOCUMENTS,
            "max_pending_jobs": store.max_pending_jobs,
            "max_storage_bytes": store.max_storage_bytes,
            "max_result_bytes": store.max_result_bytes,
            "retention_seconds": store.retention_seconds,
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
        except ResultExpiredError as error:
            raise HTTPException(410, str(error)) from None
        except OSError:
            raise HTTPException(503, "Cannot read job storage.") from None
        except ValueError:
            raise HTTPException(409, "Result is not available.") from None

    @app.get("/v1/jobs/{job_id}/result")
    def result(job_id: str):
        return result_document(job_id)

    @app.get("/v1/jobs/{job_id}/export")
    def export(
        job_id: str, format: str = "json", view: str | None = None, table_id: str | None = None
    ):
        try:
            spec = ExportSpec(format=format, view=view, table_id=table_id)
        except ValidationError:
            raise HTTPException(422, "Unsupported export format.") from None
        document = result_document(job_id)
        if document.provider_schema is None and spec.format in {"text", "jsonl", "html"}:
            return StreamingResponse(
                iter_export(document, spec), media_type=EXPORT_MEDIA_TYPES[spec.format]
            )
        try:
            content = (
                render_workbook(document, spec) if spec.format == "xlsx" else render(document, spec)
            )
            return Response(content, media_type=EXPORT_MEDIA_TYPES[spec.format])
        except ExportError as error:
            raise HTTPException(422, str(error)) from None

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
