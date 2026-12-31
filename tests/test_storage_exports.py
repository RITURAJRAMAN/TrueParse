import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from trueparse import ExportSpec, ParseConfig, Parser
from trueparse.exceptions import ResourceLimitError, ResultExpiredError, StorageLimitError
from trueparse.jobs import JobStore
from trueparse.server import create_app


def test_quota_cleanup_and_retry_key(tmp_path, pdf_bytes):
    app = create_app(tmp_path, start_worker=False, max_storage_bytes=len(pdf_bytes))
    store = app.state.store
    inputs = [("report.pdf", pdf_bytes)]
    job = store.submit(inputs, ParseConfig(), idempotency_key="once")
    with pytest.raises(StorageLimitError):
        store.submit(inputs, ParseConfig())
    assert store.cleanup(0) == []
    store.cancel(job["id"])
    artifact = tmp_path / job["id"] / "source.pdf"
    assert store.cleanup(0, dry_run=True) == [job["id"]]
    assert artifact.exists()
    assert store.cleanup(0) == [job["id"]]
    assert not artifact.exists()
    assert store.submit(inputs, ParseConfig(), idempotency_key="once")["id"] == job["id"]
    with TestClient(app) as client:
        expired = client.get(f"/v1/jobs/{job['id']}/result")
        assert expired.status_code == 410
        assert expired.json()["error"]["code"] == "RESULT_EXPIRED"
    store.cleanup(0, reuse_keys=True)
    assert store.submit(inputs, ParseConfig(), idempotency_key="once")["id"] != job["id"]


def test_late_attempt_cannot_publish(tmp_path, pdf_bytes):
    store = JobStore(tmp_path)
    store.submit([("report.pdf", pdf_bytes)], ParseConfig())
    first = store.claim()
    stale = tmp_path / first["id"] / "result-1.json"
    stale.write_text("{}", encoding="utf-8")
    store.recover()
    assert not stale.exists()
    second = store.claim()
    store.finish(first["id"], "succeeded", result="old", attempt=first["attempt"])
    assert store.get(second["id"])["state"] == "running"


def test_cleanup_resumes_after_artifact_deletion_fails(tmp_path, pdf_bytes, monkeypatch):
    store = JobStore(tmp_path)
    job = store.submit([("report.pdf", pdf_bytes)], ParseConfig())
    store.cancel(job["id"])
    source = tmp_path / job["id"] / "source.pdf"
    unlink = Path.unlink

    def interrupted(path, *args, **kwargs):
        if path == source:
            raise PermissionError("Fixture simulates a file in use.")
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", interrupted)
        with pytest.raises(OSError, match="cleanup remains pending"):
            store.cleanup(0)

    reopened = JobStore(tmp_path)
    assert source.exists()
    assert reopened.get(job["id"])["artifacts_removed"] == 0
    with pytest.raises(ResultExpiredError):
        reopened.result(job["id"])
    reopened.cleanup(0)
    assert not source.exists()
    assert reopened.get(job["id"])["artifacts_removed"] == 1


def test_stream_exports_and_preserve_destination_on_limit(tmp_path, pdf_bytes):
    with Parser() as parser:
        result = parser.parse(pdf_bytes)
    assert "Revenue" in result.render(ExportSpec(format="text"))
    assert "Revenue" in result.render(ExportSpec(format="html"))
    spec = ExportSpec(format="jsonl")
    path = result.export(spec, tmp_path / "result.jsonl")
    saved = path.read_bytes()
    assert [json.loads(line)["index"] for line in saved.splitlines()] == [0, 1]
    with pytest.raises(ResourceLimitError):
        result.export(spec, path, max_bytes=1)
    assert path.read_bytes() == saved


def test_saved_result_read_releases_writer_lock(tmp_path, pdf_bytes, monkeypatch):
    store = JobStore(tmp_path)
    job = store.submit([("report.pdf", pdf_bytes)], ParseConfig())
    store.claim()
    name = "result-1.json"
    (tmp_path / job["id"] / name).write_text('{"status":"complete"}', encoding="utf-8")
    store.finish(job["id"], "succeeded", result=name)
    load = json.load

    def read(stream):
        with store.connect() as db:
            db.execute("PRAGMA busy_timeout=0")
            db.execute("BEGIN IMMEDIATE")
        return load(stream)

    monkeypatch.setattr(json, "load", read)
    assert store.result(job["id"]) == {"status": "complete"}


def test_checked_path_handles_windows_delete_pending_shm(tmp_path, monkeypatch):
    import os
    from types import SimpleNamespace

    from trueparse.storage import checked_path

    shm = tmp_path / "jobs.sqlite-shm"
    shm.write_bytes(b"")
    real_lstat = type(shm).lstat

    def fake_lstat(self, *args, **kwargs):
        info = real_lstat(self, *args, **kwargs)
        return SimpleNamespace(
            st_mode=info.st_mode,
            st_nlink=0,
            st_file_attributes=getattr(info, "st_file_attributes", 0),
        )

    monkeypatch.setattr(type(shm), "lstat", fake_lstat)
    if os.name == "nt":
        assert checked_path(shm, missing_ok=True) == shm
        with pytest.raises(OSError, match="Unsafe managed storage entry"):
            checked_path(shm, missing_ok=False)
    else:
        with pytest.raises(OSError, match="Unsafe managed storage entry"):
            checked_path(shm, missing_ok=True)


def test_checked_path_rejects_hard_link(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from trueparse.storage import checked_path

    target = tmp_path / "artifact.json"
    target.write_bytes(b"{}")
    real_lstat = type(target).lstat

    def fake_lstat(self, *args, **kwargs):
        info = real_lstat(self, *args, **kwargs)
        return SimpleNamespace(
            st_mode=info.st_mode,
            st_nlink=2,
            st_file_attributes=getattr(info, "st_file_attributes", 0),
        )

    monkeypatch.setattr(type(target), "lstat", fake_lstat)
    with pytest.raises(OSError, match="Unsafe managed storage entry"):
        checked_path(target, missing_ok=True)
