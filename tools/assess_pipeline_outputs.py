"""Score fixed, source-checked layout/value expectations against upstream outputs."""

import argparse
import json
import re
import unicodedata
from html import unescape
from html.parser import HTMLParser
from pathlib import Path


def plain(text):
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"<[^>]+>", " ", text)
    return " ".join(
        unicodedata.normalize("NFKC", unescape(text)).replace("\\", "").replace("*", "").split()
    )


def compact(text):
    return re.sub(r"\s+", "", plain(text)).casefold()


class TableReader(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.row = -1
        self.cells = []
        self.occupied = set()
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row += 1
        elif tag in {"td", "th"}:
            attrs = dict(attrs)
            column = 0
            while (self.row, column) in self.occupied:
                column += 1
            rs, cs = int(attrs.get("rowspan", 1)), int(attrs.get("colspan", 1))
            if self.row < 0 or not (1 <= rs <= 500 and 1 <= cs <= 100):
                raise ValueError("Invalid upstream table span")
            self.cell = {
                "row": self.row,
                "column": column,
                "row_span": rs,
                "col_span": cs,
                "text": "",
            }
            for r in range(self.row, self.row + rs):
                for c in range(column, column + cs):
                    self.occupied.add((r, c))
        elif tag == "br" and self.cell is not None:
            self.cell["text"] += " "

    def handle_data(self, data):
        if self.cell is not None:
            self.cell["text"] += data

    def handle_endtag(self, tag):
        if tag in {"td", "th"} and self.cell is not None:
            self.cells.append(self.cell)
            self.cell = None


def tables_from_payload(payload):
    if isinstance(payload, dict) and "native_tables" in payload:
        return [
            {
                "rows": table["row_count"],
                "columns": table["column_count"],
                "cells": [
                    {
                        "row": cell["row"],
                        "column": cell["column"],
                        "row_span": cell["row_span"],
                        "col_span": cell["col_span"],
                        "text": cell.get("normalized_text") or cell["raw_text"],
                    }
                    for cell in table["cells"]
                ],
            }
            for table in payload["native_tables"]
        ]
    if isinstance(payload, list):
        payload = {
            "parsing_res_list": [
                {"block_label": region["label"], "block_content": region.get("content", "")}
                for page in payload
                for region in page
            ]
        }
    if "tables" in payload:
        return [
            {
                "rows": t["data"]["num_rows"],
                "columns": t["data"]["num_cols"],
                "cells": [
                    {
                        "row": c["start_row_offset_idx"],
                        "column": c["start_col_offset_idx"],
                        "row_span": c["row_span"],
                        "col_span": c["col_span"],
                        "text": c["text"],
                    }
                    for c in t["data"]["table_cells"]
                ],
            }
            for t in payload["tables"]
        ]
    result = []
    for block in payload.get("res", payload).get("parsing_res_list", []):
        if block.get("block_label") != "table":
            continue
        parser = TableReader()
        parser.feed(block["block_content"])
        if parser.cells:
            result.append(
                {
                    "rows": max(c["row"] + c["row_span"] for c in parser.cells),
                    "columns": max(c["column"] + c["col_span"] for c in parser.cells),
                    "cells": parser.cells,
                }
            )
    return result


def cell_value(table, row_label, column_label):
    rows = [cell for cell in table["cells"] if compact(row_label) in compact(cell["text"])]
    columns = [cell for cell in table["cells"] if compact(column_label) in compact(cell["text"])]
    if len(rows) != 1 or len(columns) != 1:
        return None
    row, column = rows[0]["row"], columns[0]["column"]
    matches = [
        cell["text"]
        for cell in table["cells"]
        if cell["row"] <= row < cell["row"] + cell["row_span"]
        and cell["column"] <= column < cell["column"] + cell["col_span"]
    ]
    return matches[0] if len(matches) == 1 else None


def envelope_page(envelope, number):
    schema = envelope.get("provider_schema")
    if schema is None:
        from trueparse import ExportSpec
        from trueparse.ir import Document
        from trueparse.result import ParseResult

        document = Document.model_validate(envelope)
        document.pages = [page for page in document.pages if page.index + 1 == number]
        document.selected_page_numbers = [number]
        return ParseResult(document).render(ExportSpec(format="markdown")), {
            "native_tables": [table.model_dump() for table in document.pages[0].tables]
        }
    payload = envelope["provider_document"]
    if schema == "document_collection":
        entry = next(p for p in payload["pages"] if p["page_number"] == number)
        return envelope_page(entry["selected_document"], number)
    if schema == "docling_document":
        from docling_core.types.doc import DoclingDocument

        document = DoclingDocument.model_validate(payload)
        return document.export_to_markdown(page_no=number), {
            "tables": [
                table
                for table in payload.get("tables", [])
                if any(prov["page_no"] == number for prov in table.get("prov", []))
            ]
        }
    page = next(p for p in payload["pages"] if p["page_number"] == number)
    if schema == "paddleocr_vl":
        from trueparse.backends.paddle_codec import markdown_from_snapshot

        return markdown_from_snapshot(page["document"], embed_images=False), page["document"][
            "result"
        ]
    if schema == "glmocr_sdk":
        from trueparse.backends.glm_codec import markdown_from_snapshot

        return markdown_from_snapshot(page["document"], embed_images=False), page["document"][
            "json_result"
        ]
    raise ValueError("Expected a complete provider document")


def assess(folder, expectations):
    envelope_path = folder / "document-layout.json"
    envelope = (
        json.loads(envelope_path.read_text(encoding="utf-8")) if envelope_path.exists() else None
    )
    if envelope is not None:
        report = {"identity": {"source_sha256": envelope["source_sha256"]}}
    else:
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    if report["identity"]["source_sha256"] != expectations["source_sha256"]:
        raise ValueError("Acceptance expectations belong to a different PDF")
    checks = []
    for page, spec in expectations["pages"].items():
        base = folder / f"page-{int(page):03d}"
        if envelope is not None and int(page) not in envelope["selected_page_numbers"]:
            checks.append(
                {"page": int(page), "check": "page_outputs", "passed": False, "actual": "missing"}
            )
            continue
        if envelope is not None:
            markdown, page_payload = envelope_page(envelope, int(page))
        elif not (base / "document.json").exists() or not (base / "document.md").exists():
            checks.append(
                {"page": int(page), "check": "page_outputs", "passed": False, "actual": "missing"}
            )
            continue
        else:
            markdown = (base / "document.md").read_text(encoding="utf-8")
            page_payload = json.loads((base / "document.json").read_text(encoding="utf-8"))
        tables = tables_from_payload(page_payload)
        for phrase in spec.get("phrases", []):
            checks.append(
                {
                    "page": int(page),
                    "check": "text:" + phrase,
                    "passed": phrase.casefold() in plain(markdown).casefold(),
                }
            )
        headings = [plain(line) for line in markdown.splitlines() if re.match(r"^#{1,6}\s", line)]
        for heading in spec.get("headings", []):
            checks.append(
                {
                    "page": int(page),
                    "check": "heading:" + heading,
                    "passed": any(heading.casefold() in line.casefold() for line in headings),
                }
            )
        if "ordered" in spec:
            positions = [compact(markdown).find(compact(text)) for text in spec["ordered"]]
            checks.append(
                {
                    "page": int(page),
                    "check": "reading_order",
                    "passed": all(p >= 0 for p in positions)
                    and positions == sorted(set(positions)),
                    "actual": positions,
                }
            )
        if "table_shape" in spec:
            shapes = [[t["rows"], t["columns"]] for t in tables]
            checks.append(
                {
                    "page": int(page),
                    "check": "table_shape",
                    "passed": spec["table_shape"] in shapes,
                    "expected": spec["table_shape"],
                    "actual": shapes,
                }
            )
        if "table_count" in spec:
            checks.append(
                {
                    "page": int(page),
                    "check": "table_count",
                    "passed": len(tables) == spec["table_count"],
                    "actual": len(tables),
                }
            )
        for index, row, column, expected in spec.get("cells", []):
            actual = cell_value(tables[index], row, column) if index < len(tables) else None
            checks.append(
                {
                    "page": int(page),
                    "check": f"cell:{index}:{row}:{column}",
                    "passed": actual is not None and compact(actual) == compact(expected),
                    "expected": expected,
                    "actual": actual,
                }
            )
    return {
        "profile": folder.name,
        "passed": sum(c["passed"] for c in checks),
        "total": len(checks),
        "checks": checks,
        "scope": expectations["scope"],
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folders", type=Path, nargs="+")
    cli.add_argument(
        "--expectations", type=Path, default=Path("tests/fixtures/annual_report_acceptance.json")
    )
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    expectations = json.loads(args.expectations.read_text(encoding="utf-8"))
    results = [assess(folder, expectations) for folder in args.folders]
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    for result in results:
        print(
            f"{result['profile']}: {result['passed']}/{result['total']} source-checked spot checks"
        )


if __name__ == "__main__":
    main()
