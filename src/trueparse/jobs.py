"""Single-coordinator durable queue. Document-level retries, not page checkpoints."""

import hashlib
import json
import logging
import os
import sqlite3
import time
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path

from .config import LEGACY_DEFAULTS, ParseConfig
from .exceptions import (
    BackendPolicyError,
    IdempotencyConflictError,
    InputError,
    QueueFullError,
    ResultExpiredError,
)
from .input import validate_pdf
from .job_schema import initialize
from .job_states import TERMINAL
from .limits import (
    DEFAULT_PENDING_JOBS,
    MAX_BATCH_BYTES,
    MAX_BATCH_DOCUMENTS,
)
from .presets import validate_mode
from .storage import checked_path, expire, managed_files, open_result, require_space

LOGGER = logging.getLogger(__name__)


class JobStore:
    def __init__(
        self,
        root: str | Path,
        *,
        enabled_modes=("native",),
        max_pending_jobs=DEFAULT_PENDING_JOBS,
        max_storage_bytes: int | None = None,
        max_result_bytes: int | None = None,
        retention_seconds: int | None = None,
    ):
        if type(max_pending_jobs) is not int or max_pending_jobs < 1:
            raise ValueError("max_pending_jobs must be a positive integer")
        self.max_pending_jobs = max_pending_jobs
        for limit in (max_storage_bytes, max_result_bytes, retention_seconds):
            if limit is not None and (type(limit) is not int or limit <= 0):
                raise ValueError("Storage and retention limits must be positive integers.")
        self.max_storage_bytes = max_storage_bytes
        self.max_result_bytes = max_result_bytes
        self.retention_seconds = retention_seconds
        self.enabled_modes = frozenset({"native", *(validate_mode(m) for m in enabled_modes)})
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.root.chmod(0o700)
        with self.connect() as db:
            initialize(db)

    @contextmanager
    def connect(self):
        path = checked_path(self.root / "jobs.sqlite", missing_ok=True)
        for suffix in ("-wal", "-shm", "-journal"):
            checked_path(path.with_name(path.name + suffix), missing_ok=True)
        db = sqlite3.connect(path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def submit(
        self,
        inputs: list[tuple[str, bytes]],
        config: ParseConfig,
        *,
        batch=False,
        mode="native",
        idempotency_key=None,
    ):
        # Recheck at durable admission, not only at the HTTP boundary.
        config.validate_for_mode(mode)
        if mode not in self.enabled_modes:
            raise BackendPolicyError("Requested mode is not enabled by the server operator")
        if idempotency_key is not None and (
            not isinstance(idempotency_key, str)
            or not 1 <= len(idempotency_key) <= 128
            or any(not 33 <= ord(c) <= 126 for c in idempotency_key)
        ):
            raise InputError("Idempotency-Key must contain 1–128 visible ASCII characters")
        if not inputs or len(inputs) > MAX_BATCH_DOCUMENTS or (not batch and len(inputs) != 1):
            raise InputError("Submit 1 document per job or 1–20 documents per batch.")
        if sum(len(data) for _, data in inputs) > MAX_BATCH_BYTES:
            raise InputError("Batch exceeds 64 MiB.")
        for _, data in inputs:
            validate_pdf(data, config.max_file_bytes)
        batch_id = uuid.uuid4().hex if batch else None
        if idempotency_key is not None:
            options = config.model_dump(mode="json")
            for key, default_val in (
                ("ocr_engine", "auto"),
                ("ocr_dpi", 150),
                ("ocr_workers", 0),
                ("force_ocr", False),
            ):
                if options.get(key) == default_val:
                    options.pop(key, None)
            fingerprint = hashlib.sha256(
                json.dumps(
                    {
                        "batch": batch,
                        "mode": mode,
                        "options": {**LEGACY_DEFAULTS, **options},
                        "inputs": [
                            (name, hashlib.sha256(data).hexdigest()) for name, data in inputs
                        ],
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
        ids = [uuid.uuid4().hex for _ in inputs]
        written = []
        try:
            with self.connect() as db:
                db.execute("BEGIN IMMEDIATE")
                if idempotency_key is not None:
                    existing = db.execute(
                        "SELECT * FROM submissions WHERE key=?", (idempotency_key,)
                    ).fetchone()
                    if existing is not None:
                        if existing["fingerprint"] != fingerprint:
                            raise IdempotencyConflictError(
                                "Idempotency-Key was already used with different input"
                            )
                        return (
                            self.batch(existing["result_id"])
                            if existing["batch"]
                            else self.get(existing["result_id"])
                        )
                pending = db.execute(
                    "SELECT count(*) FROM jobs WHERE state IN ('queued','running','cancel_requested')"
                ).fetchone()[0]
                if pending + len(inputs) > self.max_pending_jobs:
                    raise QueueFullError("Outstanding job limit reached; retry after jobs finish")
                require_space(
                    self.root, self.max_storage_bytes, sum(len(data) for _, data in inputs)
                )
                for job_id, (_, data) in zip(ids, inputs):
                    directory = self.root / job_id
                    directory.mkdir(mode=0o700)
                    written.append(directory)
                    (directory / ".trueparse-job").touch()
                    with (directory / "source.pdf").open("wb") as source:
                        source.write(data)
                        source.flush()
                        os.fsync(source.fileno())
                if batch_id:
                    db.execute("INSERT INTO batches VALUES (?, ?)", (batch_id, time.time()))
                for job_id, (name, _) in zip(ids, inputs):
                    db.execute(
                        "INSERT INTO jobs(id,batch_id,name,state,options,created,mode) VALUES(?,?,?,?,?,?,?)",
                        (
                            job_id,
                            batch_id,
                            name,
                            "queued",
                            config.model_dump_json(),
                            time.time(),
                            mode,
                        ),
                    )
                if idempotency_key is not None:
                    db.execute(
                        "INSERT INTO submissions VALUES(?,?,?,?)",
                        (idempotency_key, fingerprint, batch_id or ids[0], int(batch)),
                    )
        except Exception:
            for directory in written:
                (directory / "source.pdf").unlink(missing_ok=True)
                (directory / ".trueparse-job").unlink(missing_ok=True)
                directory.rmdir()
            raise
        return self.batch(batch_id) if batch_id else self.get(ids[0])

    def get(self, job_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(job_id)
        return dict(row)

    def batch(self, batch_id):
        with self.connect() as db:
            if db.execute("SELECT id FROM batches WHERE id=?", (batch_id,)).fetchone() is None:
                raise KeyError(batch_id)
            jobs = [
                dict(row)
                for row in db.execute(
                    "SELECT * FROM jobs WHERE batch_id=? ORDER BY created,id", (batch_id,)
                )
            ]
        counts = {
            state: sum(j["state"] == state for j in jobs)
            for state in sorted(TERMINAL | {"queued", "running", "cancel_requested"})
        }
        states = {j["state"] for j in jobs}
        if states <= TERMINAL:
            state = next(iter(states)) if len(states) == 1 else "partial"
        else:
            state = "queued" if states == {"queued"} else "running"
        return {"id": batch_id, "state": state, "counts": counts, "jobs": jobs}

    def cancel(self, job_id):
        self.get(job_id)
        with self.connect() as db:
            db.execute(
                "UPDATE jobs SET state=CASE WHEN state='queued' THEN 'cancelled' "
                "ELSE 'cancel_requested' END,finished=CASE WHEN state='queued' THEN ? ELSE finished END "
                "WHERE id=? AND state IN ('queued','running')",
                (time.time(), job_id),
            )
        return self.get(job_id)

    def cancel_batch(self, batch_id):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT id FROM batches WHERE id=?", (batch_id,)).fetchone() is None:
                raise KeyError(batch_id)
            db.execute(
                "UPDATE jobs SET state=CASE WHEN state='queued' THEN 'cancelled' "
                "ELSE 'cancel_requested' END,finished=CASE WHEN state='queued' THEN ? ELSE finished END "
                "WHERE batch_id=? AND state IN ('queued','running')",
                (time.time(), batch_id),
            )
        return self.batch(batch_id)

    def recover(self):
        # Only called after obtaining exclusive ownership of this data directory.
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            interrupted = db.execute(
                "SELECT id FROM jobs WHERE state IN ('running','cancel_requested')"
            ).fetchall()
            for job in interrupted:
                for item in managed_files(self.root / job["id"], strict=True):
                    if item.name not in {"source.pdf", ".trueparse-job"}:
                        item.unlink(missing_ok=True)
            db.execute(
                "UPDATE jobs SET state='cancelled',finished=? WHERE state='cancel_requested'",
                (time.time(),),
            )
            db.execute(
                "UPDATE jobs SET state=CASE WHEN attempt>=3 THEN 'failed' ELSE 'queued' "
                "END, error='INTERRUPTED' WHERE state='running'"
            )
            for directory in self.root.iterdir():
                files = list(managed_files(directory))
                if (
                    any(file.name == ".trueparse-job" for file in files)
                    and db.execute("SELECT id FROM jobs WHERE id=?", (directory.name,)).fetchone()
                    is None
                ):
                    for item in sorted(files, key=lambda file: file.name == ".trueparse-job"):
                        item.unlink(missing_ok=True)

    def claim(self):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT id FROM jobs WHERE state='queued' ORDER BY created,id LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            db.execute(
                "UPDATE jobs SET state='running', attempt=attempt+1,error=NULL WHERE id=?",
                (row["id"],),
            )
            claimed = dict(db.execute("SELECT * FROM jobs WHERE id=?", (row["id"],)).fetchone())
        LOGGER.info(
            "job_started id=%s mode=%s attempt=%d",
            claimed["id"],
            claimed["mode"],
            claimed["attempt"],
        )
        return claimed

    def retry_worker_failure(self, job_id, attempt, error):
        """Retry one failed worker attempt while preserving concurrent cancellation."""
        with self.connect() as db:
            cursor = db.execute(
                "UPDATE jobs SET state='queued',error=? "
                "WHERE id=? AND state='running' AND attempt=? AND attempt < 2",
                (error, job_id, attempt),
            )
            return cursor.rowcount == 1

    def finish(self, job_id, state, error=None, result=None, *, attempt=None):
        if state not in TERMINAL:
            raise ValueError("Job completion requires a terminal state.")
        with self.connect() as db:
            updated = db.execute(
                "UPDATE jobs SET state=CASE WHEN state='cancel_requested' THEN 'cancelled' "
                "ELSE ? END,error=CASE WHEN state='cancel_requested' THEN NULL ELSE ? END,"
                "result=CASE WHEN state='cancel_requested' THEN NULL ELSE ? END,finished=? "
                "WHERE id=? AND state IN ('running','cancel_requested') AND (? IS NULL OR attempt=?)",
                (state, error, result, time.time(), job_id, attempt, attempt),
            )
            row = (
                db.execute(
                    "SELECT state,mode,attempt,created,finished FROM jobs WHERE id=?", (job_id,)
                ).fetchone()
                if updated.rowcount
                else None
            )
        if row is not None:
            LOGGER.info(
                "job_finished id=%s mode=%s attempt=%d state=%s elapsed_ms=%d",
                job_id,
                row["mode"],
                row["attempt"],
                row["state"],
                max(0, round((row["finished"] - row["created"]) * 1000)),
            )

    def state_counts(self):
        with self.connect() as db:
            rows = db.execute("SELECT state,COUNT(*) AS count FROM jobs GROUP BY state").fetchall()
        counts = dict.fromkeys(sorted(TERMINAL | {"queued", "running", "cancel_requested"}), 0)
        counts.update({row["state"]: row["count"] for row in rows if row["state"] in counts})
        return counts

    def cleanup(self, age_seconds, *, dry_run=False, reuse_keys=False):
        if type(age_seconds) is not int or age_seconds < 0:
            raise ValueError("Minimum age must be a nonnegative integer.")
        return expire(self, age_seconds, dry_run=dry_run, reuse_keys=reuse_keys)

    def result(self, job_id):
        with ExitStack() as files:
            with self.connect() as db:
                db.execute("BEGIN IMMEDIATE")
                job = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
                if job is None:
                    raise KeyError(job_id)
                if job["purged"] is not None:
                    raise ResultExpiredError("Job artifacts have expired.")
                if job["state"] not in {"succeeded", "partial", "failed"} or not job["result"]:
                    raise ValueError("Result is not available.")
                stream = files.enter_context(open_result(self.root, job_id, job["result"]))
            return json.load(stream)


from .supervision import JobWorker  # noqa: E402, F401 — stable import path
