"""Generate resumable Markdown/JSON comparisons with per-page progress.

Existing checkpoints are reusable only for the same input, configuration, and
source implementation. No uploads or temporary copies of source PDFs are made.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

from trueparse import ExportSpec, ParseConfig, Parser
from trueparse.ir import Document, Issue
from trueparse.reconstruction.layout import horizontal_rules, reconstruct_layout
from trueparse.reconstruction.vision_tables import reconstruct_region_table
from trueparse.result import ParseResult
from trueparse.status import document_status


def save(result, destination):
    for view in ("layout", "structured", "text"):
        result.export(ExportSpec(view=view), destination / f"document-{view}.json")
    result.export(ExportSpec(format="markdown"), destination / "document.md")
    # The full evidence JSON must reproduce the exact Markdown representation.
    restored = ParseResult(
        Document.model_validate_json(
            (destination / "document-layout.json").read_text(encoding="utf-8")
        )
    )
    if restored.render(ExportSpec(format="markdown")) != result.render(
        ExportSpec(format="markdown")
    ):
        raise AssertionError("Layout JSON round-trip changed Markdown")


def append_document(document, incoming):
    if document is None:
        return incoming
    if (document.source_sha256, document.page_count, document.provider_schema) != (
        incoming.source_sha256,
        incoming.page_count,
        incoming.provider_schema,
    ):
        raise ValueError("Cannot merge results from different sources or providers")
    if set(document.selected_page_numbers).intersection(incoming.selected_page_numbers):
        raise ValueError("Cannot merge duplicate source pages")
    if document.provider_schema in {"paddleocr_vl", "glmocr_sdk", "document_collection"}:
        document.provider_document["pages"].extend(incoming.provider_document["pages"])
        document.provider_document["pages"].sort(key=lambda p: p["page_number"])
    elif document.provider_schema is not None:
        raise ValueError(
            "This provider requires document-level conversion rather than page concatenation"
        )
    document.pages.extend(incoming.pages)
    if "font_recoveries" in document.manifest:
        document.manifest["font_recoveries"] = json.dumps(
            json.loads(document.manifest["font_recoveries"])
            + json.loads(incoming.manifest.get("font_recoveries", "[]"))
        )
    return document


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pdf", type=Path)
    cli.add_argument("--pages", required=True, help="Inclusive range, for example 55-74")
    cli.add_argument(
        "--modes",
        nargs="+",
        choices=("native", "zeroocr", "glmocr", "paddleocr"),
        default=["native"],
    )
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--cache-dir", type=Path, default=Path(".models"))
    cli.add_argument("--offline", action="store_true")
    cli.add_argument(
        "--reconstruct-only",
        action="store_true",
        help="Rebuild structure from completed saved extraction evidence without repeating inference",
    )
    cli.add_argument(
        "--restart",
        action="store_true",
        help="Replace this runner's previous comparison for all its recorded modes",
    )
    args = cli.parse_args()
    first, last = map(int, args.pages.split("-"))
    if first < 1 or last < first:
        cli.error("pages must be an ascending one-based range")
    pages = list(range(first, last + 1))
    config = ParseConfig(image_assets="embedded")
    source = args.pdf.read_bytes()
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted((root / "src/trueparse").rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    identity = {
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "code_sha256": digest.hexdigest(),
        "config": config.model_dump(),
        "pages": pages,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    summary_path = args.output / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if args.reconstruct_only:
            import pdfplumber

            if any(
                summary["identity"][key] != identity[key]
                for key in ("source_sha256", "config", "pages")
            ):
                cli.error("Reconstruction requires the same PDF, configuration and page selection")
            if any(not summary["modes"].get(mode, {}).get("complete") for mode in args.modes):
                cli.error("Finish extraction for each requested mode before reconstruction")
            with pdfplumber.open(args.pdf) as pdf:
                for mode in args.modes:
                    destination = args.output / mode
                    document = Document.model_validate_json(
                        (destination / "document-layout.json").read_text(encoding="utf-8")
                    )
                    if document.provider_schema is not None:
                        save(ParseResult(document), destination)
                        print(
                            f"{mode}: provider graph serialization verified; no native reconstruction applied",
                            flush=True,
                        )
                        continue
                    for page in document.pages:
                        native = pdf.pages[page.index]
                        unit = float(native.page_obj.attrs.get("UserUnit", 1))
                        page.horizontal_rules = horizontal_rules(
                            native, unit, native.bbox[:2], page.width
                        )
                        page.tables = [
                            table for table in page.tables if table.source_region_id is None
                        ]
                        page.issues = [
                            issue for issue in page.issues if issue.code != "MODEL_TABLE_INVALID"
                        ]
                        for region in page.visual_elements:
                            if (
                                region.role != "table"
                                or not region.raw_response
                                or region.details.get("truncated")
                            ):
                                continue
                            owned = {
                                index
                                for table in page.tables
                                for index in table.source_word_indices
                            }
                            if owned.intersection(region.source_word_indices):
                                continue
                            try:
                                table = reconstruct_region_table(region, page)
                            except ValueError as error:
                                page.issues.append(
                                    Issue(
                                        code="MODEL_TABLE_INVALID",
                                        message=f"Model table rejected ({error}); source evidence retained.",
                                        page_index=page.index,
                                    )
                                )
                                page.status = "partial"
                            else:
                                page.tables.append(table)
                                region.selected = False
                        reconstruct_layout(page)
                        native.close()
                        state = summary["modes"][mode]["pages"][str(page.index + 1)]
                        state["content_blocks"] = len(page.content_blocks)
                        state["tables"] = len(page.tables)
                        state["issues"] = [issue.code for issue in page.issues]
                        state["status"] = page.status
                    document.status = document_status(document.pages)
                    document.manifest["reconstruction_code_sha256"] = identity["code_sha256"]
                    document.manifest["extraction_code_sha256"] = summary["identity"]["code_sha256"]
                    save(ParseResult(document), destination)
                    print(
                        f"{mode}: rebuilt structure from saved evidence; no new model inference",
                        flush=True,
                    )
            summary["reconstruction_code_sha256"] = identity["code_sha256"]
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            return
        if args.restart:
            if not set(summary["modes"]) <= set(args.modes):
                cli.error("Restart must include every previously recorded mode")
            summary = {"identity": identity, "modes": {}}
        if summary["identity"] != identity:
            cli.error(
                "Output belongs to a different source/configuration/implementation; choose another output directory"
            )
    else:
        summary = {"identity": identity, "modes": {}}
    for mode in args.modes:
        destination = args.output / mode
        destination.mkdir(parents=True, exist_ok=True)
        state = summary["modes"].setdefault(mode, {"pages": {}, "complete": False})
        checkpoint = destination / "document-layout.json"
        document = (
            Document.model_validate_json(checkpoint.read_text(encoding="utf-8"))
            if checkpoint.exists() and state["pages"]
            else None
        )
        completed = {page.index + 1 for page in document.pages} if document else set()
        with Parser(config, cache_dir=args.cache_dir, offline=args.offline) as parser:
            for number in pages:
                if number in completed:
                    continue
                print(f"{mode}: starting PDF page {number}", flush=True)
                started = time.monotonic()
                try:
                    result = parser.parse(source, mode=mode, page_numbers=[number])
                    page = result.document.pages[0]
                    document = append_document(document, result.document)
                    document.selected_page_numbers = sorted(p.index + 1 for p in document.pages)
                    document.pages.sort(key=lambda p: p.index)
                    document.status = document_status(document.pages)
                    save(ParseResult(document), destination)
                    state["pages"][str(number)] = {
                        "seconds": round(time.monotonic() - started, 3),
                        "status": page.status,
                        "words": len(page.words),
                        "content_blocks": len(page.content_blocks),
                        "tables": len(page.tables),
                        "regions": len(page.visual_elements),
                        "recognitions": sum(e.type == "recognition" for e in page.visual_elements),
                        "issues": [issue.code for issue in page.issues],
                    }
                    if document.provider_schema == "paddleocr_vl":
                        snapshot = result.document.provider_document["pages"][0]["document"][
                            "result"
                        ]
                        blocks = snapshot["parsing_res_list"]
                        state["pages"][str(number)].update(
                            words=None,
                            content_blocks=len(blocks),
                            tables=sum(b["block_label"] == "table" for b in blocks),
                            regions=len(blocks),
                        )
                    state.pop("error", None)
                except Exception as error:
                    state["error"] = {
                        "page": number,
                        "type": type(error).__name__,
                        "message": str(error),
                    }
                    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
                    raise
                state["complete"] = len(document.pages) == len(pages)
                summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
                print(
                    f"{mode}: saved page {number}, {state['pages'][str(number)]['seconds']:.2f}s, {page.status}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
