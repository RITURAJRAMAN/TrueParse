"""Exercise the public complete-pipeline path offline and verify lossless exports."""

import argparse
import json
import logging
import socket
import time
from pathlib import Path

from trueparse import ExportSpec, ParseConfig, Parser
from trueparse.backends.statistics import table_count
from trueparse.ir import Document
from trueparse.result import ParseResult


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pdf", type=Path)
    cli.add_argument("--pages", nargs="+", type=int, default=[55, 56, 62, 69, 73, 181])
    cli.add_argument("--cache", type=Path, default=Path(".models"))
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--mode", choices=["docling", "paddleocr", "glmocr"], default="docling")
    cli.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    original_connect = socket.socket.connect

    def denied(*unused_args, **unused_kwargs):
        raise AssertionError("Offline document pipeline attempted a network connection")

    socket.socket.connect = denied
    started = time.monotonic()
    logger = logging.getLogger("trueparse.backends.paddle")
    logger.setLevel(logging.INFO)
    logger.addHandler(logging.StreamHandler())
    glm_logger = logging.getLogger("trueparse.backends.glm")
    glm_logger.setLevel(logging.INFO)
    glm_logger.addHandler(logging.StreamHandler())
    try:
        with Parser(
            ParseConfig(image_assets="embedded"),
            cache_dir=args.cache,
            device=args.device,
            offline=True,
        ) as parser:
            result = parser.parse(args.pdf, mode=args.mode, page_numbers=args.pages)
            expected = sorted(args.pages)
            assert result.document.selected_page_numbers == expected
            if args.mode == "docling":
                assert sorted(map(int, result.document.provider_document["pages"])) == expected
            else:
                assert [
                    p["page_number"] for p in result.document.provider_document["pages"]
                ] == expected
            assert [page.index + 1 for page in result.document.pages] == expected
            assert all(page.status != "failed" for page in result.document.pages)
            assert all(
                str(picture["image"]["uri"]).startswith("data:")
                for picture in result.document.provider_document.get("pictures", [])
                if picture.get("image")
            )
            for view in ("layout", "structured", "text"):
                result.export(ExportSpec(view=view), args.output / f"document-{view}.json")
            markdown = result.render(ExportSpec(format="markdown"))
            result.export(ExportSpec(format="markdown"), args.output / "document.md")
            restored = Document.model_validate_json(
                (args.output / "document-layout.json").read_text(encoding="utf-8")
            )
            assert ParseResult(restored).render(ExportSpec(format="markdown")) == markdown
            structured = json.loads(result.render(ExportSpec(view="structured")))
            assert structured["document"] == result.document.provider_document
            # A model-enabled call must never make later omitted-mode calls use models.
            native = parser.parse(args.pdf, page_numbers=[args.pages[0]])
            assert native.document.provider_schema is None
            assert native.document.manifest["mode"] == "native"
            report = {
                "pages": expected,
                "mode": args.mode,
                "page_count": result.document.page_count,
                "seconds": round(time.monotonic() - started, 3),
                "offline_network_denied": True,
                "json_markdown_roundtrip": True,
                "provider_graph_preserved": True,
                "native_default_preserved": True,
                "tables": table_count(result.document),
                "status": result.document.status,
                "accuracy_certified": False,
            }
    finally:
        socket.socket.connect = original_connect
    (args.output / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
