import time

from fastapi.testclient import TestClient

from trueparse.server import create_app


def test_metrics_are_opt_in_and_count_jobs(tmp_path, pdf_bytes):
    app = create_app(tmp_path, start_worker=False)
    with TestClient(app) as client:
        assert client.get("/metrics").status_code == 404
    app = create_app(tmp_path, start_worker=False, enable_metrics=True)
    with TestClient(app) as client:
        assert (
            client.post("/v1/jobs", files={"file": ("fixture.pdf", pdf_bytes)}).status_code == 202
        )
        response = client.get("/metrics")
        assert response.status_code == 200
        assert 'trueparse_jobs{state="queued"} 1' in response.text
        assert 'trueparse_jobs{state="failed"} 0' in response.text


def test_body_budget_precedes_multipart_parsing(tmp_path):
    from trueparse.server import BodyLimit

    app = create_app(tmp_path, start_worker=False)
    app.add_middleware(BodyLimit, limit=100)
    with TestClient(app) as client:
        assert client.post("/v1/jobs", content=b"x" * 101).status_code == 413


def test_batch_admission_does_not_leave_jobs_on_validation_failure(tmp_path, pdf_bytes):
    app = create_app(tmp_path, start_worker=False)
    with TestClient(app) as client:
        response = client.post(
            "/v1/batches", files=[("files", ("one.pdf", pdf_bytes)), ("files", ("bad.pdf", b"bad"))]
        )
        assert response.status_code == 422
        with app.state.store.connect() as db:
            assert db.execute("SELECT count(*) FROM jobs").fetchone()[0] == 0


def test_api_batch_lifecycle_and_exports(tmp_path, pdf_bytes):
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/health/ready").status_code == 200
        response = client.post(
            "/v1/batches",
            files=[
                ("files", ("one.pdf", pdf_bytes, "application/pdf")),
                ("files", ("two.pdf", pdf_bytes, "application/pdf")),
            ],
        )
        assert response.status_code == 202
        batch = response.json()
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            batch = client.get(f"/v1/batches/{batch['id']}").json()
            if batch["state"] == "succeeded":
                break
            time.sleep(0.05)
        assert batch["counts"]["succeeded"] == 2
        job_id = batch["jobs"][0]["id"]
        assert client.get(f"/v1/jobs/{job_id}/result").json()["schema_version"] == "0.4.0"
        assert "Revenue" in client.get(f"/v1/jobs/{job_id}/export?format=text").text
        text_json = client.get(f"/v1/jobs/{job_id}/export?format=json&view=text").json()
        assert "Revenue" in text_json["pages"][0]["text"]
        assert client.get(f"/v1/jobs/{job_id}/export?format=markdown&view=text").status_code == 422
        assert client.get(f"/v1/jobs/{job_id}/export?format=unknown").status_code == 422


def test_validation_not_found_and_cancel(tmp_path, pdf_bytes):
    with TestClient(create_app(tmp_path, start_worker=False)) as client:
        assert client.get("/v1/capabilities").status_code == 200
        assert client.get("/health/ready").status_code == 503
        assert client.get("/v1/jobs/missing").status_code == 404
        for options in ('{"unknown":1}', '{"max_file_bytes":999999999}', "notjson"):
            assert (
                client.post(
                    "/v1/jobs", files={"file": ("test.pdf", pdf_bytes)}, data={"options": options}
                ).status_code
                == 422
            )
        job = client.post("/v1/jobs", files={"file": ("test.pdf", pdf_bytes)}).json()
        assert "options" not in job
        assert client.get(f"/v1/jobs/{job['id']}/result").status_code == 409
        assert client.post(f"/v1/jobs/{job['id']}/cancel").json()["state"] == "cancelled"
        assert client.get("/docs").status_code == 404
        assert client.get("/openapi.json").status_code == 200


def test_worker_enabled_server_refuses_submission_after_coordinator_stops(tmp_path, pdf_bytes):
    app = create_app(tmp_path)
    with TestClient(app) as client:
        app.state.worker.stop()
        for endpoint, field in (("/v1/jobs", "file"), ("/v1/batches", "files")):
            response = client.post(endpoint, files={field: ("test.pdf", pdf_bytes)})
            assert response.status_code == 503
        with app.state.store.connect() as db:
            assert db.execute("SELECT count(*) FROM jobs").fetchone()[0] == 0
