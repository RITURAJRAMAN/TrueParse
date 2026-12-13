"""Verify the complete document backend through a real supervised API job."""

import argparse
import io
import json
import tempfile
import time
from pathlib import Path


def main():
    import pypdfium2 as pdfium
    from fastapi.testclient import TestClient

    from trueparse import ExportSpec
    from trueparse.backends.statistics import table_count
    from trueparse.ir import Document
    from trueparse.result import ParseResult
    from trueparse.server import create_app

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pdf", type=Path)
    cli.add_argument("--cache", type=Path, default=Path(".models"))
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--mode", choices=["docling", "paddleocr", "glmocr"], default="docling")
    cli.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    cli.add_argument("--pages", nargs="+", type=int, default=[55, 69])
    args = cli.parse_args()
    started = time.monotonic()
    content = io.BytesIO()
    with pdfium.PdfDocument(args.pdf) as pdf, pdfium.PdfDocument.new() as sample:
        sample.import_pages(pdf, [number - 1 for number in args.pages])
        sample.save(content)
    with tempfile.TemporaryDirectory(prefix="trueparse-api-check-") as directory:
        app = create_app(
            directory,
            enabled_modes=[args.mode],
            cache_dir=args.cache.resolve(),
            device=args.device,
            offline=True,
            job_timeout=300,
        )
        with TestClient(app) as client:
            print(f"API ready after {time.monotonic() - started:.1f}s", flush=True)
            assert client.get("/health/ready").status_code == 200
            capabilities = client.get("/v1/capabilities").json()
            assert capabilities["mode_schemas"][args.mode] == "0.3.0"
            response = client.post(
                "/v1/jobs",
                data={"mode": args.mode},
                files={"file": ("two-pages.pdf", content.getvalue(), "application/pdf")},
            )
            assert response.status_code == 202, response.text
            job_id = response.json()["id"]
            deadline = time.monotonic() + 320
            last_state = None
            next_progress = time.monotonic()
            while time.monotonic() < deadline:
                job = client.get(f"/v1/jobs/{job_id}").json()
                if job["state"] != last_state:
                    print(f"API job: {job['state']}", flush=True)
                    last_state = job["state"]
                if time.monotonic() >= next_progress:
                    print(
                        f"API verification: {time.monotonic() - started:.1f}s elapsed; state={job['state']}",
                        flush=True,
                    )
                    next_progress = time.monotonic() + 10
                if job["state"] in {"succeeded", "partial", "failed", "cancelled"}:
                    break
                time.sleep(0.25)
            assert job["state"] in {"succeeded", "partial"}, job
            result = client.get(f"/v1/jobs/{job_id}/result")
            assert result.status_code == 200, result.text
            document = Document.model_validate(result.json())
            assert (
                document.provider_schema
                == (
                    {
                        "docling": "docling_document",
                        "paddleocr": "paddleocr_vl",
                        "glmocr": "document_collection",
                    }[args.mode]
                )
            )
            assert document.selected_page_numbers == list(range(1, len(args.pages) + 1))
            markdown = client.get(f"/v1/jobs/{job_id}/export?format=markdown")
            assert markdown.status_code == 200
            assert markdown.text == ParseResult(document).render(ExportSpec(format="markdown"))
            structured = client.get(f"/v1/jobs/{job_id}/export?format=json&view=structured")
            assert structured.status_code == 200
            assert structured.json()["document"] == document.provider_document
            report = {
                "readiness": True,
                "worker_completed": True,
                "job_state": job["state"],
                "provider_schema": document.provider_schema,
                "pages": len(document.pages),
                "tables": table_count(document),
                "markdown_matches_saved_graph": True,
                "structured_graph_preserved": True,
                "offline_worker_configured": True,
                "elapsed_seconds": round(time.monotonic() - started, 3),
            }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
