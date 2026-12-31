import time

import pytest

from trueparse import ParseConfig
from trueparse.exceptions import InputError
from trueparse.jobs import TERMINAL, JobStore, JobWorker


def wait_for(store, job_id, states=TERMINAL):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        job = store.get(job_id)
        if job["state"] in states:
            return job
        time.sleep(0.03)
    raise AssertionError(f"Timed out waiting for {job_id}: {store.get(job_id)}")


def test_durable_batch_independent_failures(tmp_path, pdf_bytes):
    store = JobStore(tmp_path)
    batch = store.submit(
        [("good.pdf", pdf_bytes), ("bad.pdf", b"%PDF-broken")], ParseConfig(), batch=True
    )
    store = JobStore(tmp_path)
    worker = JobWorker(store)
    worker.start()
    try:
        results = [wait_for(store, job["id"]) for job in batch["jobs"]]
        assert {job["state"] for job in results} == {"succeeded", "failed"}
        assert store.batch(batch["id"])["state"] == "partial"
        good = next(job for job in results if job["state"] == "succeeded")
        assert "Revenue" in store.result(good["id"])["pages"][0]["blocks"][0]["raw_text"]
    finally:
        worker.stop()


def test_batch_validation_is_atomic(tmp_path, pdf_bytes):
    store = JobStore(tmp_path)
    with pytest.raises(InputError):
        store.submit([("ok", pdf_bytes), ("bad", b"not-pdf")], ParseConfig(), batch=True)
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM jobs").fetchone()[0] == 0


def test_worker_reuses_process_and_stops_it(tmp_path, pdf_bytes):
    store = JobStore(tmp_path)
    worker = JobWorker(store)
    worker.start()
    try:
        first = store.submit([("one", pdf_bytes)], ParseConfig())
        assert wait_for(store, first["id"])["state"] == "succeeded"
        child = worker.child
        second = store.submit([("two", pdf_bytes)], ParseConfig())
        assert wait_for(store, second["id"])["state"] == "succeeded"
        assert worker.child.pid == child.pid
    finally:
        worker.stop()
    assert child.poll() is not None


def test_worker_start_failure_retries_once(tmp_path, pdf_bytes, monkeypatch):
    store = JobStore(tmp_path)
    job = store.submit([("report.pdf", pdf_bytes)], ParseConfig())
    worker = JobWorker(store)
    original = worker._ensure_child
    attempts = []

    def start():
        attempts.append(1)
        if len(attempts) == 1:
            raise OSError("fixture")
        original()

    monkeypatch.setattr(worker, "_ensure_child", start)
    worker.start()
    try:
        result = wait_for(store, job["id"])
        assert result["state"] == "succeeded"
        assert result["attempt"] == 2
    finally:
        worker.stop()


def test_worker_failure_retry_respects_cancellation(tmp_path, pdf_bytes):
    store = JobStore(tmp_path)
    job = store.submit([("report.pdf", pdf_bytes)], ParseConfig())
    claimed = store.claim()
    store.cancel(job["id"])
    assert not store.retry_worker_failure(job["id"], claimed["attempt"], "WORKER_FAILED")
    store.finish(job["id"], "failed", "WORKER_FAILED", attempt=claimed["attempt"])
    assert store.get(job["id"])["state"] == "cancelled"


def test_worker_memory_limit_terminates_process(tmp_path, pdf_bytes):
    store = JobStore(tmp_path)
    job = store.submit([("test", pdf_bytes)], ParseConfig())
    worker = JobWorker(store, max_memory_mb=1)
    worker.start()
    try:
        assert wait_for(store, job["id"])["error"] == "MEMORY_LIMIT"
    finally:
        worker.stop()


def test_disabled_queued_model_does_not_run_native(tmp_path, pdf_bytes):
    store = JobStore(tmp_path, enabled_modes=["ocr"])
    job = store.submit([("test", pdf_bytes)], ParseConfig(), mode="ocr")
    reopened = JobStore(tmp_path)
    worker = JobWorker(reopened)
    worker.start()
    try:
        result = wait_for(reopened, job["id"])
        assert result["state"] == "failed"
        assert result["error"] == "MODE_DISABLED"
    finally:
        worker.stop()


@pytest.mark.parametrize(
    "setting",
    [
        {"timeout": float("nan")},
        {"timeout": 0},
        {"max_memory_mb": float("inf")},
        {"max_memory_mb": -1},
    ],
)
def test_worker_rejects_unbounded_or_invalid_limits(tmp_path, setting):
    with pytest.raises(ValueError):
        JobWorker(JobStore(tmp_path), **setting)


def test_orphan_watchdog_exits_when_parent_identity_is_wrong(tmp_path):
    import os
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from trueparse.worker import watch_parent; watch_parent()",
            str(tmp_path),
            str(os.getpid()),
            "0",
        ],
        timeout=10,
    )
    assert result.returncode == 1


def test_legacy_job_mode_migration(tmp_path):
    import json
    import sqlite3

    with sqlite3.connect(tmp_path / "jobs.sqlite") as db:
        db.execute(
            "CREATE TABLE jobs(id TEXT PRIMARY KEY, batch_id TEXT, name TEXT, state TEXT, options TEXT, created REAL, attempt INTEGER DEFAULT 0,error TEXT,result TEXT)"
        )
        db.execute(
            "INSERT INTO jobs(id,name,state,options,created) VALUES(?,?,?,?,?)",
            (
                "old",
                "old.pdf",
                "queued",
                json.dumps({"backend": "glm-ocr", "model_policy": "allow_vision"}),
                1,
            ),
        )
    job = JobStore(tmp_path).get("old")
    assert job["mode"] == "native"
    assert job["state"] == "failed"
    assert job["error"] == "UNSUPPORTED_LEGACY_BACKEND"
    assert json.loads(job["options"]) == {}


def test_queued_cancellation_and_recovery(tmp_path, pdf_bytes):
    store = JobStore(tmp_path)
    batch = store.submit([("one", pdf_bytes), ("two", pdf_bytes)], ParseConfig(), batch=True)
    first = store.claim()
    assert first["attempt"] == 1
    store.recover()
    assert store.get(first["id"])["state"] == "queued"
    store.cancel_batch(batch["id"])
    assert store.batch(batch["id"])["state"] == "cancelled"
    assert store.claim() is None


def test_recovery_attempt_budget(tmp_path, pdf_bytes):
    store = JobStore(tmp_path)
    job = store.submit([("test", pdf_bytes)], ParseConfig())
    for _ in range(3):
        store.claim()
        store.recover()
    assert store.get(job["id"])["state"] == "failed"


def test_running_cancellation(tmp_path, pdf_bytes):
    store = JobStore(tmp_path)
    job = store.submit([("test", pdf_bytes)], ParseConfig())
    worker = JobWorker(store)
    worker.start()
    try:
        wait_for(store, job["id"], {"running"})
        store.cancel(job["id"])
        assert wait_for(store, job["id"])["state"] == "cancelled"
    finally:
        worker.stop()


def test_cancel_discards_unpublished_result(tmp_path, pdf_bytes, monkeypatch):
    store = JobStore(tmp_path)
    job = store.submit([("test", pdf_bytes)], ParseConfig())
    worker = JobWorker(store)
    original = worker._terminate
    created = []

    def terminate():
        if worker.child and not created:
            (tmp_path / job["id"] / "result-1.json").write_text("{}", encoding="utf-8")
            created.append(True)
        original()

    monkeypatch.setattr(worker, "_terminate", terminate)
    worker.start()
    try:
        wait_for(store, job["id"], {"running"})
        store.cancel(job["id"])
        assert wait_for(store, job["id"])["state"] == "cancelled"
        assert created and not (tmp_path / job["id"] / "result-1.json").exists()
        assert (tmp_path / job["id"] / "source.pdf").exists()
    finally:
        worker.stop()


def test_worker_timeout_and_exclusive_coordinator(tmp_path, pdf_bytes):
    store = JobStore(tmp_path)
    job = store.submit([("test", pdf_bytes)], ParseConfig())
    worker = JobWorker(store, timeout=0.001)
    worker.start()
    try:
        with pytest.raises(RuntimeError):
            JobWorker(store).start()
        assert wait_for(store, job["id"])["error"] == "TIMEOUT"
        worker.timeout = 120
        recovery = store.submit([("next.pdf", pdf_bytes)], ParseConfig())
        assert wait_for(store, recovery["id"])["state"] == "succeeded"
    finally:
        worker.stop()


def test_failed_worker_start_releases_coordinator_lock(tmp_path, monkeypatch):
    import sqlite3

    store = JobStore(tmp_path)
    worker = JobWorker(store)
    with monkeypatch.context() as patch:
        patch.setattr(
            store, "recover", lambda: (_ for _ in ()).throw(sqlite3.OperationalError("fault"))
        )
        with pytest.raises(sqlite3.OperationalError):
            worker.start()
    assert worker.lock is None
    replacement = JobWorker(store)
    replacement.start()
    replacement.stop()


def test_transient_claim_failure_recovers_without_extra_attempt(tmp_path, pdf_bytes, monkeypatch):
    import sqlite3

    store = JobStore(tmp_path)
    job = store.submit([("one", pdf_bytes)], ParseConfig())
    original = store.claim
    calls = []

    def claim():
        calls.append(True)
        if len(calls) == 1:
            raise sqlite3.OperationalError("database is locked")
        return original()

    monkeypatch.setattr(store, "claim", claim)
    worker = JobWorker(store)
    worker.start()
    try:
        completed = wait_for(store, job["id"])
        assert completed["state"] == "succeeded"
        assert completed["attempt"] == 1
    finally:
        worker.stop()


def test_queue_queries_use_indexes_with_retained_history(tmp_path):
    store = JobStore(tmp_path)
    with store.connect() as db:
        db.executemany(
            "INSERT INTO jobs(id,name,state,options,created,mode) VALUES(?,?,?,?,?,?)",
            [(f"old{i}", "history.pdf", "succeeded", "{}", i, "native") for i in range(2000)],
        )
        plan = " ".join(
            row[3]
            for row in db.execute(
                "EXPLAIN QUERY PLAN SELECT id FROM jobs WHERE state='queued' ORDER BY created,id LIMIT 1"
            )
        )
        assert "jobs_state_created" in plan and "TEMP B-TREE" not in plan
        plan = " ".join(
            row[3]
            for row in db.execute(
                "EXPLAIN QUERY PLAN SELECT * FROM jobs WHERE batch_id=? ORDER BY created,id",
                ("batch",),
            )
        )
        assert "jobs_batch_created" in plan
        assert db.execute("SELECT count(*) FROM jobs").fetchone()[0] == 2000


def test_atomic_batch_cancel_preserves_completed_children(tmp_path, pdf_bytes):
    store = JobStore(tmp_path)
    batch = store.submit(
        [("one", pdf_bytes), ("two", pdf_bytes), ("three", pdf_bytes)], ParseConfig(), batch=True
    )
    completed = store.claim()
    store.finish(completed["id"], "succeeded")
    running = store.claim()
    result = store.cancel_batch(batch["id"])
    states = {job["id"]: job["state"] for job in result["jobs"]}
    assert states[completed["id"]] == "succeeded"
    assert states[running["id"]] == "cancel_requested"
    assert list(states.values()).count("cancelled") == 1


def test_lockfile_write_failure_closes_file(tmp_path, monkeypatch):
    import io
    from pathlib import Path

    store = JobStore(tmp_path)

    class BrokenLock(io.BytesIO):
        def write(self, data):
            raise OSError("write failure")

    lock = BrokenLock()
    monkeypatch.setattr(Path, "open", lambda *args, **kwargs: lock)
    worker = JobWorker(store)
    with pytest.raises(OSError, match="write failure"):
        worker.start()
    assert lock.closed and worker.lock is None


def test_claim_retries_are_bounded(tmp_path, monkeypatch):
    import sqlite3

    store = JobStore(tmp_path)
    worker = JobWorker(store)
    calls = []

    def locked():
        calls.append(True)
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(store, "claim", locked)
    monkeypatch.setattr(worker.stop_event, "wait", lambda delay: False)
    with pytest.raises(sqlite3.OperationalError):
        worker._claim()
    assert len(calls) == 4
