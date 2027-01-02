"""Pure-Python serialization and rendering for ``trueparse_ocr_v1`` provider documents."""

from __future__ import annotations

import json
import re
from html import escape
from html.parser import HTMLParser

from ..config import ExportSpec
from ..exporters import provider_view
from ..ir import Document, Issue, Page
from ..status import document_status
from .recognizer import OCRPageResult, PageImage

PROVIDER_SCHEMA = "trueparse_ocr_v1"
MARGIN_LABELS = frozenset({"header", "footer"})
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_ALLOWED_TABLE_TAGS = frozenset({"table", "thead", "tbody", "tfoot", "tr", "th", "td"})
_DROP_CONTENT_TAGS = frozenset({"script", "style", "iframe", "object", "embed", "svg"})
_SPAN_TAGS = frozenset({"td", "th"})


def _escape_raw_html(text: str) -> str:
    """Prevent active HTML/script tags from leaking into Markdown exports."""
    return text.replace("<", "&lt;")


def _sanitize_table_html(html: str) -> str:
    """Rebuild table HTML using an allowlist parser (no regex tag filtering)."""

    class _TableSanitizer(HTMLParser):
        def __init__(self) -> None:
            super().__init__(convert_charrefs=True)
            self.parts: list[str] = []
            self._open_tags: list[str] = []
            self._drop_stack: list[str] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            tag = tag.lower()
            if tag in _DROP_CONTENT_TAGS:
                self._drop_stack.append(tag)
                return
            if self._drop_stack:
                return
            if tag == "br":
                self.parts.append("<br>")
                return
            if tag not in _ALLOWED_TABLE_TAGS:
                return
            attr_text = ""
            if tag in _SPAN_TAGS:
                seen: set[str] = set()
                for name, value in attrs:
                    attr_name = name.lower()
                    if attr_name not in {"rowspan", "colspan"} or attr_name in seen:
                        continue
                    seen.add(attr_name)
                    span = _parse_span(value)
                    if span > 1:
                        attr_text += f' {attr_name}="{span}"'
            self._open_tags.append(tag)
            self.parts.append(f"<{tag}{attr_text}>")

        def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            tag = tag.lower()
            if self._drop_stack or tag in _DROP_CONTENT_TAGS:
                return
            if tag == "br":
                self.parts.append("<br>")

        def handle_endtag(self, tag: str) -> None:
            tag = tag.lower()
            if tag in self._drop_stack:
                while self._drop_stack:
                    if self._drop_stack.pop() == tag:
                        break
                return
            if self._drop_stack or tag not in _ALLOWED_TABLE_TAGS:
                return
            if tag not in self._open_tags:
                return
            while self._open_tags:
                open_tag = self._open_tags.pop()
                self.parts.append(f"</{open_tag}>")
                if open_tag == tag:
                    break

        def handle_data(self, data: str) -> None:
            if not self._drop_stack:
                self.parts.append(escape(data, quote=False))

        def result(self) -> str:
            while self._open_tags:
                self.parts.append(f"</{self._open_tags.pop()}>")
            return "".join(self.parts)

    sanitizer = _TableSanitizer()
    sanitizer.feed(html)
    sanitizer.close()
    return sanitizer.result()


def _parse_span(value: str | None) -> int:
    if not value:
        return 1
    try:
        return max(1, int(value.strip()))
    except ValueError:
        return 1


def build_ocr_provider_payload(
    page_images: list[PageImage],
    page_results: list[OCRPageResult],
    *,
    engine_name: str,
) -> dict:
    """Build the JSON-safe ``trueparse_ocr_v1`` provider payload."""
    results_by_number = {res.page_number: res for res in page_results}
    pages_payload = []
    for image in page_images:
        res = results_by_number.get(image.page_number)
        blocks = []
        if res is not None:
            for block in res.blocks:
                entry = {
                    "id": block.id,
                    "index": block.index,
                    "label": block.label,
                    "bbox_points": list(block.bbox_points),
                    "bbox_pixels": list(block.bbox_pixels),
                    "confidence": float(block.confidence),
                    "content_markdown": block.content_markdown,
                    "content_html": block.content_html,
                    "content_text": block.content_text,
                }
                if block.quad_points is not None:
                    entry["quad_points"] = [list(pt) for pt in block.quad_points]
                blocks.append(entry)
        pages_payload.append(
            {
                "page_number": image.page_number,
                "page_index": image.page_index,
                "source_width_points": float(image.width_points),
                "source_height_points": float(image.height_points),
                "rotation": int(image.rotation),
                "render_scale": float(image.render_scale),
                "engine": res.engine_name if res is not None and res.engine_name else engine_name,
                "elapsed_seconds": float(res.elapsed_seconds) if res is not None else 0.0,
                "blocks": blocks,
            }
        )
    return {
        "schema": PROVIDER_SCHEMA,
        "engine": engine_name,
        "pages": pages_payload,
    }


def build_ocr_document(
    *,
    source_sha256: str,
    page_count: int,
    page_images: list[PageImage],
    page_results: list[OCRPageResult],
    engine_name: str,
    manifest: dict[str, str] | None = None,
    issues: list[Issue] | None = None,
) -> Document:
    """Assemble a canonical ``Document`` IR carrying ``trueparse_ocr_v1`` payload."""
    results_by_number = {res.page_number: res for res in page_results}
    ir_pages: list[Page] = []
    for image in page_images:
        res = results_by_number.get(image.page_number)
        page_issues = list(res.issues) if res is not None else []
        status = (
            "failed"
            if any(issue.severity == "error" for issue in page_issues)
            else "partial"
            if page_issues
            else "complete"
        )
        ir_pages.append(
            Page(
                index=image.page_index,
                width=float(image.width_points),
                height=float(image.height_points),
                rotation=int(image.rotation),
                status=status,
                coordinate_space="rotated_mediabox_top_left_points",
                issues=page_issues,
            )
        )
    doc_issues = list(issues) if issues is not None else []
    payload = build_ocr_provider_payload(page_images, page_results, engine_name=engine_name)
    return Document(
        issues=doc_issues,
        provider_schema=PROVIDER_SCHEMA,
        provider_document=payload,
        source_sha256=source_sha256,
        page_count=page_count,
        selected_page_numbers=[image.page_number for image in page_images],
        status=document_status(ir_pages, doc_issues),
        extraction_scope="model_assisted",
        reading_order="provider_defined",
        manifest=dict(manifest or {}),
        pages=ir_pages,
    )


def _iter_visible_blocks(page_payload: dict, spec: ExportSpec) -> list[dict]:
    blocks = page_payload.get("blocks", [])
    if spec.include_repeated_margins:
        return blocks
    return [block for block in blocks if block.get("label") not in MARGIN_LABELS]


def _block_markdown(block: dict) -> str:
    label = block.get("label", "text")
    content_md = (block.get("content_markdown") or "").strip()
    content_html = (block.get("content_html") or "").strip()
    content_text = (block.get("content_text") or "").strip()
    if label in MARGIN_LABELS:
        raw_margin = content_text or content_md
        if not raw_margin:
            return ""
        text = escape(raw_margin, quote=True).replace("--", "&#45;&#45;")
        tag = "PageHeader" if label == "header" else "PageFooter"
        return f'<!-- {tag}="{text}" -->'
    if label == "figure":
        return content_md or "<!-- image -->"
    if label == "table":
        if content_md:
            if "<table" in content_md.lower():
                return _sanitize_table_html(content_md)
            return _escape_raw_html(content_md)
        if content_html:
            return _sanitize_table_html(content_html)
        return _escape_raw_html(content_text)
    raw = content_md or content_text
    if label == "formula":
        return raw.replace("<script", "&lt;script").replace("</script", "&lt;/script")
    return _escape_raw_html(raw)


def _block_text(block: dict) -> str:
    text = (block.get("content_text") or "").strip()
    if text:
        return text
    md = (block.get("content_markdown") or "").strip()
    if md:
        return md
    html = (block.get("content_html") or "").strip()
    if html:
        return _HTML_TAG_RE.sub(" ", html).strip()
    return ""


def render_provider(document: Document, spec: ExportSpec) -> str:
    """Render ``trueparse_ocr_v1`` documents without importing any ML SDK."""
    payload = document.provider_document or {}
    payload_pages = payload.get("pages", [])
    if spec.format == "markdown":
        status_by_index = {page.index: page.status for page in document.pages}
        rendered_pages = []
        for page_payload in payload_pages:
            page_index = page_payload["page_index"]
            page_number = page_payload["page_number"]
            status = status_by_index.get(page_index, document.status)
            blocks = [
                piece
                for block in _iter_visible_blocks(page_payload, spec)
                if (piece := _block_markdown(block))
            ]
            rendered_pages.append(
                f"<!-- page {page_number}; status {status} -->\n\n" + "\n\n".join(blocks)
            )
        return "\n\n".join(rendered_pages) + ("\n" if rendered_pages else "")

    if spec.view in {None, "layout"}:
        return document.model_dump_json(indent=2) + "\n"

    output = provider_view(document, spec.view)
    if spec.view == "text":
        status_by_index = {page.index: page.status for page in document.pages}
        issues_by_index = {
            page.index: [issue.model_dump(mode="json") for issue in page.issues]
            for page in document.pages
        }
        output["pages"] = [
            {
                "index": page_payload["page_index"],
                "status": status_by_index.get(page_payload["page_index"], document.status),
                "issues": issues_by_index.get(page_payload["page_index"], []),
                "text": "\n".join(
                    text
                    for block in _iter_visible_blocks(page_payload, spec)
                    if (text := _block_text(block))
                ),
            }
            for page_payload in payload_pages
        ]
        output["omissions"] = [
            "geometry",
            "element_boundaries_and_ids",
            "confidence_scores",
            "table_html",
        ]
    return json.dumps(output, ensure_ascii=False, indent=2) + "\n"


_OTSL_TAG_RE = re.compile(r"<(fcel|ecel|lcel|ucel|xcel|nl)>")


def is_otsl_table(text: str) -> bool:
    """Return True when a VLM table output uses OTSL cell/newline tokens."""
    return bool(_OTSL_TAG_RE.search(text))


def otsl_to_html(otsl: str) -> str:
    """Convert PaddleOCR-VL OTSL table markup into sanitized HTML ``<table>`` markup."""
    if not is_otsl_table(otsl):
        return otsl.strip()
    parts = _OTSL_TAG_RE.split(otsl)
    rows: list[list[tuple[str, str]]] = [[]]
    idx = 1
    while idx < len(parts):
        tag = parts[idx]
        text = parts[idx + 1] if idx + 1 < len(parts) else ""
        idx += 2
        if tag == "nl":
            if rows[-1]:
                rows.append([])
        else:
            rows[-1].append((tag, " ".join(text.split())))
    rows = [row for row in rows if row]
    if not rows:
        return otsl.strip()

    num_rows = len(rows)
    num_cols = max(len(row) for row in rows)
    grid: list[list[tuple[str, str]]] = [
        row + [("ecel", "")] * (num_cols - len(row)) for row in rows
    ]
    consumed = [[False] * num_cols for _ in range(num_rows)]
    html_rows: list[str] = []
    for r in range(num_rows):
        cells: list[str] = []
        for c in range(num_cols):
            if consumed[r][c]:
                continue
            tag, text = grid[r][c]
            if tag in {"lcel", "ucel", "xcel"}:
                continue
            colspan = 1
            while c + colspan < num_cols and grid[r][c + colspan][0] == "lcel":
                colspan += 1
            rowspan = 1
            while r + rowspan < num_rows and grid[r + rowspan][c][0] == "ucel":
                rowspan += 1
            for dr in range(rowspan):
                for dc in range(colspan):
                    consumed[r + dr][c + dc] = True
            attrs = ""
            if rowspan > 1:
                attrs += f' rowspan="{rowspan}"'
            if colspan > 1:
                attrs += f' colspan="{colspan}"'
            cell_tag = "th" if r == 0 else "td"
            cells.append(f"<{cell_tag}{attrs}>{escape(text, quote=False)}</{cell_tag}>")
        if cells:
            html_rows.append("<tr>" + "".join(cells) + "</tr>")
    return "<table>" + "".join(html_rows) + "</table>"


def html_table_to_markdown(html: str) -> str:
    """Convert simple HTML table markup into GitHub-flavored Markdown (fallback when no spans)."""

    class _TableParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.rows: list[list[tuple[str, int, int]]] = []
            self._row: list[tuple[str, int, int]] | None = None
            self._cell_text: list[str] | None = None
            self._rowspan = 1
            self._colspan = 1

        def handle_starttag(self, tag, attrs):
            attr_map = dict(attrs)
            if tag == "tr":
                self._row = []
            elif tag in {"td", "th"} and self._row is not None:
                self._cell_text = []
                self._rowspan = _parse_span(attr_map.get("rowspan"))
                self._colspan = _parse_span(attr_map.get("colspan"))
            elif tag == "br" and self._cell_text is not None:
                self._cell_text.append(" ")

        def handle_data(self, data):
            if self._cell_text is not None:
                self._cell_text.append(data)

        def handle_endtag(self, tag):
            if tag in {"td", "th"} and self._row is not None and self._cell_text is not None:
                text = " ".join("".join(self._cell_text).split())
                self._row.append((text, self._rowspan, self._colspan))
                self._cell_text = None
            elif tag == "tr" and self._row is not None:
                if self._row:
                    self.rows.append(self._row)
                self._row = None

    parser = _TableParser()
    parser.feed(html)
    if not parser.rows:
        return _escape_raw_html(html.strip())
    if any(rowspan > 1 or colspan > 1 for row in parser.rows for _, rowspan, colspan in row):
        return _sanitize_table_html(html.strip())
    col_count = max(len(row) for row in parser.rows)
    padded = [
        [cell[0].replace("|", "\\|") for cell in row] + [""] * (col_count - len(row))
        for row in parser.rows
    ]
    header = "| " + " | ".join(padded[0]) + " |"
    divider = "| " + " | ".join("---" for _ in range(col_count)) + " |"
    body = ["| " + " | ".join(row) + " |" for row in padded[1:]]
    return "\n".join([header, divider, *body])


def html_table_to_text(html: str) -> str:
    """Convert HTML table markup into tab-separated plain text rows."""
    from html.parser import HTMLParser

    class _TextTableParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.rows: list[list[str]] = []
            self._row: list[str] | None = None
            self._cell: list[str] | None = None

        def handle_starttag(self, tag, attrs):
            if tag == "tr":
                self._row = []
            elif tag in {"td", "th"} and self._row is not None:
                self._cell = []
            elif tag == "br" and self._cell is not None:
                self._cell.append(" ")

        def handle_data(self, data):
            if self._cell is not None:
                self._cell.append(data)

        def handle_endtag(self, tag):
            if tag in {"td", "th"} and self._row is not None and self._cell is not None:
                self._row.append(" ".join("".join(self._cell).split()))
                self._cell = None
            elif tag == "tr" and self._row is not None:
                if self._row:
                    self.rows.append(self._row)
                self._row = None

    parser = _TextTableParser()
    parser.feed(html)
    if not parser.rows:
        return " ".join(_HTML_TAG_RE.sub(" ", html).split())
    return "\n".join("\t".join(row) for row in parser.rows)
