import json
import math
import os
import random
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import httpx


class APIError(httpx.HTTPStatusError):
    def __init__(self, response):
        try:
            payload = response.json()
        except ValueError:
            payload = {}
        error = payload.get("error", {}) if isinstance(payload, dict) else {}
        if not isinstance(error, dict):
            error = {}
        self.code = error.get("code", f"HTTP_{response.status_code}")
        message = error.get("message") or response.reason_phrase
        super().__init__(str(message), request=response.request, response=response)


class TrueParseClient:
    def __init__(self, base_url="http://127.0.0.1:8000", *, timeout=30, read_retries=2):
        if type(read_retries) is not int or not 0 <= read_retries <= 5:
            raise ValueError("read_retries must be between 0 and 5")
        self.read_retries = read_retries
        self.http = httpx.Client(base_url=base_url, timeout=timeout, follow_redirects=False)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self.http.close()

    def _request(self, method, url, *, retry=True, **kwargs):
        retries = self.read_retries if method == "GET" and retry else 0
        for attempt in range(retries + 1):
            delay = random.uniform(0.1, 0.2) * (2**attempt)
            try:
                response = self.http.request(method, url, **kwargs)
            except (httpx.TimeoutException, httpx.NetworkError):
                if attempt == retries:
                    raise
            else:
                if response.is_success:
                    return response.json()
                if response.status_code not in {429, 502, 503, 504} or attempt == retries:
                    raise APIError(response)
                try:
                    retry_after = int(response.headers.get("Retry-After", "0"))
                except ValueError:
                    retry_after = 0
                if retry_after > 30:
                    raise APIError(response)
                delay = max(delay, retry_after)
            time.sleep(delay)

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

    def download(self, job_id, destination, *, format="json", view=None, table_id=None):
        target = Path(destination)
        params = {"format": format}
        params.update(
            {
                key: value
                for key, value in {"view": view, "table_id": table_id}.items()
                if value is not None
            }
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        with self.http.stream("GET", f"/v1/jobs/{job_id}/export", params=params) as response:
            if not response.is_success:
                response.read()
                raise APIError(response)
            fd, name = tempfile.mkstemp(dir=target.parent, prefix=".trueparse-")
            try:
                with os.fdopen(fd, "wb") as output:
                    for chunk in response.iter_bytes():
                        output.write(chunk)
                os.replace(name, target)
            finally:
                Path(name).unlink(missing_ok=True)
        return target

    def wait(self, job_id, *, timeout=180, poll_interval=0.2):
        if not all(math.isfinite(value) and value > 0 for value in (timeout, poll_interval)):
            raise ValueError("timeout and poll_interval must be positive")
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            remaining = max(0.001, deadline - time.monotonic())
            configured = self.http.timeout
            limits = {
                key: min(getattr(configured, key) or remaining, remaining)
                for key in ("connect", "read", "write", "pool")
            }
            job = self._request(
                "GET", f"/v1/jobs/{job_id}", retry=False, timeout=httpx.Timeout(**limits)
            )
            if job["state"] in {"succeeded", "partial", "failed", "cancelled"}:
                return job
            time.sleep(min(poll_interval, max(0, deadline - time.monotonic())))
        raise TimeoutError("Client wait expired; the server job may still be running.")
