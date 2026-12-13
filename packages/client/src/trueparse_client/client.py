import json
import time
from contextlib import ExitStack
from pathlib import Path

import httpx


class TrueParseClient:
    def __init__(self, base_url="http://127.0.0.1:8000", *, timeout=30):
        self.http = httpx.Client(base_url=base_url, timeout=timeout, follow_redirects=False)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self.http.close()

    def _request(self, method, url, **kwargs):
        response = self.http.request(method, url, **kwargs)
        response.raise_for_status()
        return response.json()

    def submit(self, path, *, options=None, mode="native", idempotency_key=None):
        path = Path(path)
        with path.open("rb") as stream:
            return self._request(
                "POST",
                "/v1/jobs",
                files={"file": (path.name, stream, "application/pdf")},
                data={"options": json.dumps(options or {}), "mode": mode},
                headers={"Idempotency-Key": idempotency_key} if idempotency_key is not None else {},
            )

    def submit_batch(self, paths, *, options=None, mode="native", idempotency_key=None):
        with ExitStack() as stack:
            files = []
            for source in paths:
                path = Path(source)
                files.append(
                    ("files", (path.name, stack.enter_context(path.open("rb")), "application/pdf"))
                )
            return self._request(
                "POST",
                "/v1/batches",
                files=files,
                data={"options": json.dumps(options or {}), "mode": mode},
                headers={"Idempotency-Key": idempotency_key} if idempotency_key is not None else {},
            )

    def status(self, job_id):
        return self._request("GET", f"/v1/jobs/{job_id}")

    def batch_status(self, batch_id):
        return self._request("GET", f"/v1/batches/{batch_id}")

    def cancel(self, job_id):
        return self._request("POST", f"/v1/jobs/{job_id}/cancel")

    def cancel_batch(self, batch_id):
        return self._request("POST", f"/v1/batches/{batch_id}/cancel")

    def result(self, job_id):
        return self._request("GET", f"/v1/jobs/{job_id}/result")

    def wait(self, job_id, *, timeout=180, poll_interval=0.2):
        if timeout <= 0 or poll_interval <= 0:
            raise ValueError("timeout and poll_interval must be positive")
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            job = self.status(job_id)
            if job["state"] in {"succeeded", "partial", "failed", "cancelled"}:
                return job
            time.sleep(min(poll_interval, max(0, deadline - time.monotonic())))
        raise TimeoutError("Client wait expired; the server job may still be running.")
