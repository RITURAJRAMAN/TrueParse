import socket
import subprocess
import sys
import time

import httpx
from trueparse_client import TrueParseClient

from trueparse import Parser
from trueparse.processes import kill_process_tree


def test_client_against_real_source_server(tmp_path, pdf_bytes):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    root = tmp_path / "jobs"
    source = tmp_path / "source.pdf"
    source.write_bytes(pdf_bytes)
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "trueparse",
            "serve",
            "--host",
            "0.0.0.0",
            "--data-dir",
            str(root),
            "--port",
            str(port),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    url = f"http://127.0.0.1:{port}"
    try:
        with TrueParseClient(url) as client:
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                try:
                    if client.http.get("/health/ready").status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                time.sleep(0.05)
            job = client.submit(source, idempotency_key="source-job")
            assert client.submit(source, idempotency_key="source-job")["id"] == job["id"]
            assert client.wait(job["id"], timeout=20)["state"] == "succeeded"
            assert client.result(job["id"]) == Parser().parse(pdf_bytes).document.model_dump(
                mode="json"
            )
            downloaded = client.download(job["id"], tmp_path / "export.txt", format="text")
            assert "Revenue" in downloaded.read_text(encoding="utf-8")
            batch = client.submit_batch([source, source], idempotency_key="source-batch")
            assert (
                client.submit_batch([source, source], idempotency_key="source-batch")["id"]
                == batch["id"]
            )
            for child in batch["jobs"]:
                assert client.wait(child["id"], timeout=20)["state"] == "succeeded"
            assert client.batch_status(batch["id"])["counts"]["succeeded"] == 2
    finally:
        kill_process_tree(process)


def test_cli_batch_returns_failure_but_writes_successes(tmp_path, pdf_bytes):
    good, bad = tmp_path / "good.pdf", tmp_path / "bad.pdf"
    good.write_bytes(pdf_bytes)
    bad.write_bytes(b"bad")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "trueparse",
            "parse",
            str(good),
            str(bad),
            str(good),
            "--output",
            str(tmp_path / "out"),
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 1
    assert len(list((tmp_path / "out").glob("*.json"))) == 2
