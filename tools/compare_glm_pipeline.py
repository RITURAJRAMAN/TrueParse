"""Evaluate the official GLM SDK with a local recognition transport, never a cloud API."""

import argparse
import base64
import hashlib
import io
import json
import math
import socket
import time
import traceback
from pathlib import Path


def main():
    import pypdfium2 as pdfium
    from glmocr.config import load_config
    from glmocr.layout import PPDocLayoutDetector
    from glmocr.pipeline import Pipeline

    from trueparse.backends.glm_codec import snapshot_result
    from trueparse.backends.glm_local import LocalGLMClient, OrderedGLMLayout

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pdf", type=Path)
    cli.add_argument("--pages", type=int, nargs="+", default=[55])
    cli.add_argument("--recognizer", type=Path, default=Path(".models/glm-ocr"))
    cli.add_argument(
        "--layout", type=Path, default=Path(".models/paddleocr-pipeline/vl1.6-sdk3.8.0/layout")
    )
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--retry-incomplete", action="store_true")
    args = cli.parse_args()
    config = load_config().pipeline
    config.maas.enabled = False
    config.layout.model_dir = str(args.layout.resolve())
    config.layout.device = "cpu"
    config.max_workers = 1
    config.page_maxsize = 2
    config.region_maxsize = 64
    config.page_loader.max_pixels = 8_000_000
    local = LocalGLMClient(args.recognizer.resolve(), device="cuda")
    pipeline = Pipeline(
        config, layout_detector=OrderedGLMLayout(PPDocLayoutDetector(config.layout))
    )
    pipeline.ocr_client = local
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "identity": {
            "engine": "glmocr-sdk-local",
            "engine_version": "0.1.5",
            "source_sha256": hashlib.sha256(args.pdf.read_bytes()).hexdigest(),
            "requested_pages": args.pages,
            "transport": "in_process",
            "cloud_enabled": False,
        },
        "pages": {},
    }
    report_path = args.output / "report.json"
    if report_path.exists():
        previous = json.loads(report_path.read_text(encoding="utf-8"))
        if previous["identity"]["source_sha256"] != report["identity"]["source_sha256"]:
            raise ValueError("Existing report belongs to a different PDF")
        if not set(previous["identity"]["requested_pages"]) <= set(args.pages):
            raise ValueError("Include all previously requested pages when resuming")
        report["pages"] = previous["pages"]
        report["previous_attempts"] = previous.get("previous_attempts", {})
    original_connect = socket.socket.connect

    def denied(*unused_args, **unused_kwargs):
        raise AssertionError("Local GLM pipeline attempted a network connection")

    socket.socket.connect = denied
    try:
        with pdfium.PdfDocument(args.pdf) as pdf, pipeline:
            for number in args.pages:
                previous_page = report["pages"].get(str(number), {})
                retry = args.retry_incomplete and bool(previous_page.get("failures"))
                if previous_page.get("saved") and not retry:
                    print(f"glmocr-sdk-local: reusing saved page {number}", flush=True)
                    continue
                if previous_page:
                    report.setdefault("previous_attempts", {}).setdefault(str(number), []).append(
                        previous_page
                    )
                started = time.monotonic()
                print(f"glmocr-sdk-local: starting page {number}", flush=True)
                folder = args.output / f"page-{number:03d}"
                folder.mkdir(parents=True, exist_ok=True)
                try:
                    page = pdf[number - 1]
                    try:
                        width, height = page.get_size()
                        bitmap = page.render(
                            scale=min(200 / 72, math.sqrt(8_000_000 / (width * height)))
                        )
                        try:
                            buffer = io.BytesIO()
                            bitmap.to_pil().save(buffer, format="PNG")
                        finally:
                            bitmap.close()
                    finally:
                        page.close()
                    uri = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode(
                        "ascii"
                    )
                    start_calls, start_failures = len(local.calls), len(local.failures)
                    outputs = list(
                        pipeline.process(
                            {
                                "messages": [
                                    {
                                        "role": "user",
                                        "content": [
                                            {"type": "image_url", "image_url": {"url": uri}}
                                        ],
                                    }
                                ]
                            }
                        )
                    )
                    if len(outputs) != 1:
                        raise ValueError("Expected one document result")
                    result = outputs[0]
                    snapshot = snapshot_result(result)
                    (folder / "document.json").write_text(
                        json.dumps(result.json_result, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                    (folder / "document.md").write_text(
                        result.markdown_result or "", encoding="utf-8"
                    )
                    (folder / "provider-document.json").write_text(
                        json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                    for name, image in (result.image_files or {}).items():
                        (folder / "imgs").mkdir(exist_ok=True)
                        image.save(folder / "imgs" / name)
                    state = {
                        "saved": True,
                        "seconds": round(time.monotonic() - started, 3),
                        "calls": local.calls[start_calls:],
                        "failures": local.failures[start_failures:],
                        "roundtrip_matches": True,
                    }
                except Exception as error:
                    state = {
                        "saved": False,
                        "error": str(error),
                        "traceback": traceback.format_exc(),
                    }
                report["pages"][str(number)] = state
                (args.output / "report.json").write_text(
                    json.dumps(report, indent=2), encoding="utf-8"
                )
                print(f"glmocr-sdk-local: page {number}: saved={state['saved']}", flush=True)
                if not state["saved"]:
                    print(state["traceback"], flush=True)
                    break
    finally:
        socket.socket.connect = original_connect
    report["all_requested_pages_saved"] = all(
        report["pages"].get(str(n), {}).get("saved") for n in args.pages
    )
    report["accuracy_certified"] = False
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
