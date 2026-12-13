"""Single-coordinator durable queue. Document-level retries, not page checkpoints."""

import hashlib
import json
import os
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from .config import ParseConfig
from .exceptions import BackendPolicyError, IdempotencyConflictError, InputError, QueueFullError
from .job_schema import initialize
from .job_states import TERMINAL
from .limits import (
    DEFAULT_PENDING_JOBS,
    MAX_BATCH_BYTES,
    MAX_BATCH_DOCUMENTS,
)
from .presets import validate_mode


class JobStore:
    def __init__(
        self, root: str | Path, *, enabled_modes=("native",), max_pending_jobs=DEFAULT_PENDING_JOBS
    ):
        if type(max_pending_jobs) is not int or max_pending_jobs < 1:
            raise ValueError("max_pending_jobs must be a positive integer")
        self.max_pending_jobs = max_pending_jobs
        self.enabled_modes = frozenset({"native", *(validate_mode(m) for m in enabled_modes)})
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.root.chmod(0o700)
        with self.connect() as db:
            initialize(db)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.root / "jobs.sqlite", timeout=10)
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
        validate_mode(mode)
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
            if not data.startswith(b"%PDF-") or len(data) > config.max_file_bytes:
                raise InputError("An input is not a PDF or exceeds max_file_bytes.")
        batch_id = uuid.uuid4().hex if batch else None
        if idempotency_key is not None:
            fingerprint = hashlib.sha256(
                json.dumps(
                    {
                        "batch": batch,
                        "mode": mode,
                        "options": config.model_dump(mode="json"),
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
                for job_id, (_, data) in zip(ids, inputs):
                    directory = self.root / job_id
                    directory.mkdir()
                    written.append(directory)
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
                "ELSE 'cancel_requested' END WHERE id=? AND state IN ('queued','running')",
                (job_id,),
            )
        return self.get(job_id)

    def cancel_batch(self, batch_id):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT id FROM batches WHERE id=?", (batch_id,)).fetchone() is None:
                raise KeyError(batch_id)
            db.execute(
                "UPDATE jobs SET state=CASE WHEN state='queued' THEN 'cancelled' "
                "ELSE 'cancel_requested' END WHERE batch_id=? AND state IN ('queued','running')",
                (batch_id,),
            )
        return self.batch(batch_id)

    def recover(self):
        # Only called after obtaining exclusive ownership of this data directory.
        with self.connect() as db:
            db.execute("UPDATE jobs SET state='cancelled' WHERE state='cancel_requested'")
            db.execute(
                "UPDATE jobs SET state=CASE WHEN attempt>=3 THEN 'failed' ELSE 'queued' "
                "END, error='INTERRUPTED' WHERE state='running'"
            )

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
        return claimed

    def finish(self, job_id, state, error=None, result=None):
        with self.connect() as db:
            db.execute(
                "UPDATE jobs SET state=CASE WHEN state='cancel_requested' THEN 'cancelled' "
                "ELSE ? END,error=?,result=? WHERE id=? AND state IN ('running','cancel_requested')",
                (state, error, result, job_id),
            )

    def result(self, job_id):
        job = self.get(job_id)
        if job["state"] not in {"succeeded", "partial", "failed"} or not job["result"]:
            raise ValueError("Result is not available.")
        return json.loads((self.root / job_id / job["result"]).read_text(encoding="utf-8"))


from .supervision import JobWorker  # noqa: E402, F401 — stable import path
