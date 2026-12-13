from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from trueparse import ParseConfig
from trueparse.exceptions import IdempotencyConflictError, QueueFullError
from trueparse.jobs import JobStore
from trueparse.server import create_app


@pytest.mark.parametrize("error_number,status", [(28, 507), (13, 503)])
def test_storage_failure_is_actionable(tmp_path, pdf_bytes, monkeypatch, error_number, status):
    app = create_app(tmp_path, start_worker=False)

    def fail(*args, **kwargs):
        raise OSError(error_number, "storage error")

    monkeypatch.setattr(app.state.store, "submit", fail)
    with TestClient(app) as client:
        response = client.post("/v1/jobs", files={"file": ("one.pdf", pdf_bytes)})
        assert response.status_code == status
        assert "configured directory" in response.json()["detail"]


def test_queue_atomic_batch_admission_and_running_jobs(tmp_path, pdf_bytes):
    store = JobStore(tmp_path, max_pending_jobs=2)
    job = store.submit([("one", pdf_bytes)], ParseConfig())
    store.claim()
    with pytest.raises(QueueFullError):
        store.submit([("two", pdf_bytes), ("three", pdf_bytes)], ParseConfig(), batch=True)
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM jobs").fetchone()[0] == 1
    store.finish(job["id"], "succeeded")
    assert (
        len(
            store.submit([("two", pdf_bytes), ("three", pdf_bytes)], ParseConfig(), batch=True)[
                "jobs"
            ]
        )
        == 2
    )


def test_concurrent_duplicate_submissions_and_restart(tmp_path, pdf_bytes):
    store = JobStore(tmp_path, max_pending_jobs=1)

    def submit(_):
        return store.submit([("one", pdf_bytes)], ParseConfig(), idempotency_key="retry")["id"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        ids = list(pool.map(submit, range(8)))
    assert len(set(ids)) == 1
    assert (
        JobStore(tmp_path).submit([("one", pdf_bytes)], ParseConfig(), idempotency_key="retry")[
            "id"
        ]
        == ids[0]
    )
    assert len(list(tmp_path.glob("*/source.pdf"))) == 1


def test_concurrent_distinct_submissions_cannot_exceed_capacity(tmp_path, pdf_bytes):
    store = JobStore(tmp_path, max_pending_jobs=2)

    def submit(index):
        try:
            store.submit([(str(index), pdf_bytes)], ParseConfig())
            return True
        except QueueFullError:
            return False

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(submit, range(8))) == 2


def test_batch_key_replay_and_conflicts(tmp_path, pdf_bytes):
    store = JobStore(tmp_path)
    inputs = [("one", pdf_bytes), ("two", pdf_bytes)]
    original = store.submit(inputs, ParseConfig(), batch=True, idempotency_key="batch")
    assert (
        store.submit(inputs, ParseConfig(), batch=True, idempotency_key="batch")["id"]
        == original["id"]
    )
    for changed_inputs, config, batch in [
        (list(reversed(inputs)), ParseConfig(), True),
        (inputs, ParseConfig(tables="off"), True),
        (inputs[:1], ParseConfig(), False),
        ([("one", pdf_bytes + b"\n"), inputs[1]], ParseConfig(), True),
    ]:
        with pytest.raises(IdempotencyConflictError):
            store.submit(changed_inputs, config, batch=batch, idempotency_key="batch")


def test_http_queue_and_idempotency_responses(tmp_path, pdf_bytes):
    with TestClient(create_app(tmp_path, start_worker=False, max_pending_jobs=1)) as client:

        def submit(name="one", key=None):
            return client.post(
                "/v1/jobs",
                files={"file": (name, pdf_bytes)},
                headers={"Idempotency-Key": key} if key else {},
            )

        original = submit(key="request1")
        assert original.status_code == 202
        assert submit(key="request1").json()["id"] == original.json()["id"]
        assert submit(name="changed", key="request1").status_code == 409
        full = submit()
        assert full.status_code == 429 and full.headers["Retry-After"] == "1"
        assert submit(key="bad key").status_code == 422


def test_failed_storage_write_does_not_reserve_key(tmp_path, pdf_bytes, monkeypatch):
    store = JobStore(tmp_path)

    def fail(fd):
        raise OSError("disk unavailable")

    with monkeypatch.context() as patch:
        patch.setattr("trueparse.jobs.os.fsync", fail)
        with pytest.raises(OSError):
            store.submit([("one", pdf_bytes)], ParseConfig(), idempotency_key="retry")
    assert not list(tmp_path.glob("*/source.pdf"))
    assert (
        store.submit([("one", pdf_bytes)], ParseConfig(), idempotency_key="retry")["state"]
        == "queued"
    )
