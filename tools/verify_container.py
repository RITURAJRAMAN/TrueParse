"""Run an isolated API container against a real PDF, then stop that container."""

import argparse
import hashlib
import io
import json
import subprocess
import time
from pathlib import Path

import httpx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--docker", default="docker")
    parser.add_argument("--image", default="trueparse:validation")
    parser.add_argument(
        "--mode", default="native", choices=["native", "glmocr", "paddleocr", "zeroocr", "docling"]
    )
    parser.add_argument("--pdf", type=Path, default=Path("data/InputPDF/Q226+Mgt+Report.pdf"))
    parser.add_argument("--data-dir", type=Path, help="Retain jobs in this host bind mount")
    parser.add_argument("--pages", type=int, nargs="+")
    parser.add_argument("--memory", default=None)
    parser.add_argument("--worker-memory-mb", type=int, default=None)
    parser.add_argument("--job-timeout", type=int, default=None)
    parser.add_argument("--startup-timeout", type=int, default=180)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    content = args.pdf.read_bytes()
    if args.pages:
        import pypdfium2 as pdfium

        stream = io.BytesIO()
        with pdfium.PdfDocument(content) as pdf, pdfium.PdfDocument.new() as subset:
            subset.import_pages(pdf, [number - 1 for number in args.pages])
            subset.save(stream)
        content = stream.getvalue()
    job_timeout = args.job_timeout or (120 if args.mode == "native" else 600)

    def docker(*arguments):
        return subprocess.check_output([args.docker, *arguments], text=True).strip()

    if args.data_dir:
        args.data_dir.mkdir(parents=True, exist_ok=True)
    storage_mount = (
        ["--mount", f"type=bind,source={args.data_dir.resolve()},target=/var/lib/trueparse"]
        if args.data_dir
        else ["--tmpfs", "/var/lib/trueparse:uid=10001,gid=10001,size=256m"]
    )
    default_memory = {"native": "1g", "glmocr": "10g", "paddleocr": "8g"}.get(args.mode, "6g")
    default_worker_mb = {"native": 4096, "glmocr": 9000, "paddleocr": 7000}.get(args.mode, 5500)
    container = docker(
        "run",
        "--detach",
        "--rm",
        "--memory",
        args.memory or default_memory,
        "--cpus",
        "2",
        "--pids-limit",
        "128",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--tmpfs",
        "/tmp:size=512m",
        *storage_mount,
        "-p",
        "127.0.0.1::8000",
        args.image,
        "trueparse",
        "serve",
        "--host",
        "0.0.0.0",
        "--data-dir",
        "/var/lib/trueparse",
        "--job-timeout",
        str(job_timeout),
        "--metrics",
        "--worker-memory-mb",
        str(args.worker_memory_mb or default_worker_mb),
    )
    try:
        address = docker("port", container, "8000/tcp").splitlines()[0]
        with httpx.Client(base_url=f"http://{address}", timeout=30) as client:
            deadline = time.monotonic() + args.startup_timeout
            while True:
                try:
                    ready = client.get("/health/ready")
                    if ready.status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                if time.monotonic() > deadline:
                    raise AssertionError("Container did not become ready")
                time.sleep(0.5)
            capability = client.get("/v1/capabilities")
            capability.raise_for_status()
            response = client.post(
                "/v1/jobs",
                data={"mode": args.mode},
                files={
                    "file": (args.pdf.name, content, "application/pdf"),
                },
            )
            response.raise_for_status()
            print(
                f"Container ready and job submitted after {time.monotonic() - started:.1f}s",
                flush=True,
            )
            job_id = response.json()["id"]
            deadline = time.monotonic() + job_timeout + 30
            next_progress = time.monotonic()
            while True:
                status = client.get(f"/v1/jobs/{job_id}")
                status.raise_for_status()
                job = status.json()
                if time.monotonic() >= next_progress:
                    print(
                        f"Container verification: {time.monotonic() - started:.1f}s elapsed; state={job['state']}",
                        flush=True,
                    )
                    next_progress = time.monotonic() + 10
                if job["state"] in {"succeeded", "partial", "failed", "cancelled"}:
                    break
                if time.monotonic() > deadline:
                    raise AssertionError("Container job timed out")
                time.sleep(0.5)
            assert job["state"] in {"succeeded", "partial"}, job
            result = client.get(f"/v1/jobs/{job_id}/result")
            result.raise_for_status()
            document = result.json()
            assert document["source_sha256"] == hashlib.sha256(content).hexdigest()
            if args.data_dir:
                assert (args.data_dir / job_id / "source.pdf").is_file()
                assert list((args.data_dir / job_id).glob("result-*.json"))
            assert document["manifest"]["mode"] == args.mode
            assert document["schema_version"] == capability.json()["mode_schemas"][args.mode]
            if document.get("provider_schema"):
                assert document["provider_document"]
            elif args.mode != "native":
                assert any(p["visual_elements"] for p in document["pages"])
                assert not any(
                    issue["code"]
                    in {"MODEL_LOAD_FAILED", "LAYOUT_MODEL_FAILED", "LAYOUT_DETECTION_FAILED"}
                    for page in document["pages"]
                    for issue in page["issues"]
                )
            assert document["pages"]
            if not document.get("provider_schema"):
                assert any(p["words"] for p in document["pages"])
            for view in ("layout", "structured", "text"):
                exported = client.get(
                    f"/v1/jobs/{job_id}/export", params={"format": "json", "view": view}
                )
                exported.raise_for_status()
                assert exported.json()["source_sha256"] == document["source_sha256"]
                if view == "structured" and document.get("provider_schema"):
                    assert exported.json()["document"] == document["provider_document"]
            markdown = client.get(f"/v1/jobs/{job_id}/export", params={"format": "markdown"})
            markdown.raise_for_status()
            assert markdown.text.strip()
            if not document.get("provider_schema"):
                assert "<!-- page 1;" in markdown.text
            for format in ("text", "jsonl", "html"):
                exported = client.get(f"/v1/jobs/{job_id}/export", params={"format": format})
                exported.raise_for_status()
                assert exported.content
                if format == "jsonl":
                    assert len(exported.text.splitlines()) == len(document["pages"])
            metrics = client.get("/metrics")
            metrics.raise_for_status()
            metric = f'trueparse_jobs{{state="{job["state"]}"}}'
            assert any(
                line.startswith(metric + " ") and int(line.split()[-1]) >= 1
                for line in metrics.text.splitlines()
            )
            summary = {
                "image": args.image,
                "mode": args.mode,
                "host_data_dir": str(args.data_dir.resolve()) if args.data_dir else None,
                "source": str(args.pdf),
                "state": job["state"],
                "pages": len(document["pages"]),
                "words": sum(len(p["words"]) for p in document["pages"]),
                "access": "no credentials required",
                "json_views": ["layout", "structured", "text"],
                "markdown": "passed",
                "additional_exports": ["text", "jsonl", "html"],
                "metrics": "passed",
            }
            output = args.output or Path("output/container-validation") / f"{args.mode}.json"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(json.dumps(summary, indent=2))
    except BaseException:
        try:
            print("--- Container logs (tail) ---", flush=True)
            print(
                subprocess.check_output(
                    [args.docker, "logs", "--tail", "80", container],
                    text=True,
                    stderr=subprocess.STDOUT,
                ),
                flush=True,
            )
        except Exception:
            pass
        raise
    finally:
        docker("stop", container)


if __name__ == "__main__":
    main()
