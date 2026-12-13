"""Evaluate complete upstream pipelines without importing TrueParse's extraction code."""

import argparse
import hashlib
import json
import os
import tempfile
import time
import traceback
from importlib.metadata import version
from pathlib import Path


def write_json(path, value):
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def run_docling(args):
    os.environ.setdefault("HF_HOME", str(args.cache.resolve()))
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling_core.types.doc import DoclingDocument, ImageRefMode

    options = PdfPipelineOptions()
    options.accelerator_options.device = args.device
    options.document_timeout = 300
    options.generate_picture_images = True
    options.images_scale = 2
    options.heading_hierarchy_options.enabled = True
    options.ocr_options.replace_broken_text_layer = True
    options.ocr_options.force_full_page_ocr = args.force_ocr
    identity = {
        "engine": "docling",
        "engine_version": version("docling"),
        "source_sha256": hashlib.sha256(args.pdf.read_bytes()).hexdigest(),
        "requested_pages": args.pages,
        "options": options.model_dump(mode="json"),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / "report.json"
    report = (
        json.loads(report_path.read_text(encoding="utf-8"))
        if report_path.exists()
        else {"identity": identity, "pages": {}}
    )
    if report["identity"] != identity:
        raise ValueError(
            "Existing report uses a different source, engine version, or configuration"
        )
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )
    failed = False
    for page in args.pages:
        if report["pages"].get(str(page), {}).get("saved"):
            print(f"docling: reusing saved page {page}", flush=True)
            continue
        folder = args.output / f"page-{page:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        print(f"docling: starting PDF page {page}", flush=True)
        try:
            result = converter.convert(args.pdf, page_range=(page, page), raises_on_error=False)
            document = result.document
            if not document.pages:
                raise RuntimeError(
                    f"Upstream conversion produced no pages: {result.status}: {result.errors}"
                )
            document.save_as_json(folder / "document.json", image_mode=ImageRefMode.EMBEDDED)
            markdown = document.export_to_markdown(image_mode=ImageRefMode.EMBEDDED)
            (folder / "document.md").write_text(markdown, encoding="utf-8")
            rebuilt = DoclingDocument.load_from_json(folder / "document.json")
            if rebuilt.export_to_markdown(image_mode=ImageRefMode.EMBEDDED) != markdown:
                raise AssertionError("Upstream JSON-to-Markdown round trip changed content")
            state = {
                "saved": True,
                "status": str(result.status),
                "seconds": round(time.monotonic() - started, 3),
                "tables": len(document.tables),
                "text_items": len(document.texts),
                "pictures": len(document.pictures),
                "errors": [error.model_dump(mode="json") for error in result.errors],
                "roundtrip_matches": True,
            }
        except Exception as error:
            failed = True
            state = {
                "saved": False,
                "seconds": round(time.monotonic() - started, 3),
                "error": str(error),
                "traceback": traceback.format_exc(),
            }
        report["pages"][str(page)] = state
        write_json(report_path, report)
        print(f"docling: page {page}: {json.dumps(state, ensure_ascii=True)}", flush=True)
        if not state["saved"]:
            break
    report["all_requested_pages_saved"] = all(
        report["pages"].get(str(page), {}).get("saved") for page in args.pages
    )
    report["accuracy_certified"] = False
    write_json(report_path, report)
    return 1 if failed else 0


def run_paddle(args):
    os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(args.cache.resolve()))
    import pypdfium2 as pdfium
    from paddleocr import PaddleOCRVL

    identity = {
        "engine": "paddleocr",
        "engine_version": version("paddleocr"),
        "pipeline_version": "v1.6",
        "inference_engine": "transformers",
        "source_sha256": hashlib.sha256(args.pdf.read_bytes()).hexdigest(),
        "requested_pages": args.pages,
        "device": args.device,
        "use_queues": False,
        "reading_order_constraints": args.constrain_order,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / "report.json"
    report = (
        json.loads(report_path.read_text(encoding="utf-8"))
        if report_path.exists()
        else {"identity": identity, "pages": {}}
    )
    if report["identity"] != identity:
        raise ValueError("Existing report uses a different source or configuration")
    write_json(report_path, report)
    print(
        "paddleocr: initializing official v1.6 pipeline and its matching layout model", flush=True
    )
    try:
        pipeline = PaddleOCRVL(
            pipeline_version="v1.6",
            engine="transformers",
            device="gpu:0" if args.device == "cuda" else "cpu",
            use_queues=False,
        )
        if args.constrain_order:
            from trueparse.backends.reading_order import OrderedLayoutPredictor

            internal = pipeline.paddlex_pipeline._pipeline
            internal.layout_det_model = OrderedLayoutPredictor(internal.layout_det_model)
    except Exception as error:
        report["setup_error"] = {"error": str(error), "traceback": traceback.format_exc()}
        write_json(report_path, report)
        raise
    report.pop("setup_error", None)
    failed = False
    with (
        pdfium.PdfDocument(args.pdf) as source,
        tempfile.TemporaryDirectory(prefix="trueparse-upstream-") as temporary,
    ):
        for page in args.pages:
            if report["pages"].get(str(page), {}).get("saved"):
                print(f"paddleocr: reusing saved page {page}", flush=True)
                continue
            folder = args.output / f"page-{page:03d}"
            folder.mkdir(parents=True, exist_ok=True)
            one_page = Path(temporary) / f"source-page-{page}.pdf"
            with pdfium.PdfDocument.new() as subset:
                subset.import_pages(source, [page - 1])
                subset.save(one_page)
            started = time.monotonic()
            print(f"paddleocr: starting PDF page {page}", flush=True)
            try:
                results = list(pipeline.predict(str(one_page)))
                if len(results) != 1:
                    raise RuntimeError(f"Expected one page result, got {len(results)}")
                result = results[0]
                result.save_to_json(str(folder / "document.json"))
                result.save_to_markdown(str(folder / "document.md"))
                if args.constrain_order:
                    from trueparse.backends.paddle_codec import snapshot_result

                    write_json(folder / "provider-document.json", snapshot_result(result))
                payload = result.json.get("res", result.json)
                blocks = payload.get("parsing_res_list", [])
                state = {
                    "saved": True,
                    "seconds": round(time.monotonic() - started, 3),
                    "blocks": len(blocks),
                    "tables": sum(block.get("block_label") == "table" for block in blocks),
                    "roundtrip_matches": True if args.constrain_order else None,
                }
            except Exception as error:
                failed = True
                state = {
                    "saved": False,
                    "seconds": round(time.monotonic() - started, 3),
                    "error": str(error),
                    "traceback": traceback.format_exc(),
                }
            report["pages"][str(page)] = state
            write_json(report_path, report)
            print(f"paddleocr: page {page}: {json.dumps(state, ensure_ascii=True)}", flush=True)
            if failed:
                break
    report["all_requested_pages_saved"] = all(
        report["pages"].get(str(page), {}).get("saved") for page in args.pages
    )
    report["accuracy_certified"] = False
    write_json(report_path, report)
    return 1 if failed else 0


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pdf", type=Path)
    cli.add_argument("--engine", choices=["docling", "paddleocr"], default="docling")
    cli.add_argument("--constrain-order", action="store_true")
    cli.add_argument("--pages", nargs="+", type=int, default=[55, 56, 62, 69, 73, 181])
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--cache", type=Path, default=Path(".models/upstream/docling"))
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument(
        "--force-ocr",
        action="store_true",
        help="Use the upstream full-page OCR option instead of trusting the PDF text layer",
    )
    args = cli.parse_args()
    if (
        not args.pages
        or any(page < 1 for page in args.pages)
        or len(set(args.pages)) != len(args.pages)
    ):
        cli.error("pages must be unique one-based page numbers")
    return run_docling(args) if args.engine == "docling" else run_paddle(args)


if __name__ == "__main__":
    raise SystemExit(main())
