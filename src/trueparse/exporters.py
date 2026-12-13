import json
import re
from html import escape

from .config import ExportSpec
from .ir import Document, Table, VisualElement


def content_elements(page):
    if page.structure_method:
        elements = {
            item.id: item
            for item in [
                *page.content_blocks,
                *page.tables,
                *(element for element in page.visual_elements if element.selected),
            ]
        }
        return [elements[identifier] for identifier in page.reading_order]
    owned = {index for table in page.tables for index in table.source_word_indices}
    narrative = [block for block in page.blocks if not set(block.source_word_indices) <= owned]
    return sorted(
        [*narrative, *page.tables, *(e for e in page.visual_elements if e.selected)],
        key=lambda item: (item.bbox[1], item.bbox[0]),
    )


def table_text(table):
    rows = [[""] * table.column_count for _ in range(table.row_count)]
    for cell in table.cells:
        rows[cell.row][cell.column] = cell.display_text.replace("\n", " ")
    return "\n".join("\t".join(row) for row in rows)


def escape_markdown(text):
    return (
        re.sub(r"([\\`*_{}\[\]()#+.!|>~-])", r"\\\1", text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
    )


def table_markdown(table):
    if any(cell.row_span > 1 or cell.col_span > 1 for cell in table.cells):
        lines = ["<!-- Table with merged cells; spans preserved. -->", "<table>"]
        for row in range(table.row_count):
            lines.append("<tr>")
            for cell in sorted((c for c in table.cells if c.row == row), key=lambda c: c.column):
                tag = "th" if cell.role in {"column_header", "row_header"} else "td"
                attributes = ""
                if cell.row_span > 1:
                    attributes += f' rowspan="{cell.row_span}"'
                if cell.col_span > 1:
                    attributes += f' colspan="{cell.col_span}"'
                text = escape(cell.display_text).replace("\n", "<br>")
                lines.append(f"<{tag}{attributes}>{text}</{tag}>")
            lines.append("</tr>")
        lines.append("</table>")
        return "\n".join(lines)
    rows = table_text(table).split("\n")
    inferred = table.header_status == "heuristic" and table.header_rows == [0]
    if inferred:
        header = (
            "| " + " | ".join(escape_markdown(value) for value in rows.pop(0).split("\t")) + " |"
        )
        note = "<!-- Source column headers inferred heuristically; see JSON for evidence. -->"
    else:
        header = "| " + " | ".join(f"Column {i + 1}" for i in range(table.column_count)) + " |"
        note = "<!-- Column labels are generated; source header roles are not inferred. -->"
    divider = "| " + " | ".join("---" for _ in range(table.column_count)) + " |"
    body = [
        "| " + " | ".join(escape_markdown(value) for value in row.split("\t")) + " |"
        for row in rows
    ]
    return "\n".join(
        [
            note,
            header,
            divider,
            *body,
        ]
    )


def structured_element(element):
    if isinstance(element, VisualElement):
        return element.model_dump(mode="json")
    if isinstance(element, Table):
        value = element.model_dump(mode="json")
        for cell, original in zip(value["cells"], element.cells):
            cell["text"] = original.display_text
        return value
    return {
        "id": element.id,
        "type": element.type,
        "role": element.role,
        "heading_level": element.heading_level,
        "source_block_ids": element.source_block_ids,
        "bbox": element.bbox,
        "source_word_indices": element.source_word_indices,
        "spans": [span.model_dump(mode="json") for span in element.spans],
        "text": element.display_text,
        "raw_text": element.raw_text,
        "normalizations": [edit.model_dump() for edit in element.normalizations],
        "method": element.method,
    }


def text_markdown(element):
    if element.role in {"page_number", "page_header", "page_footer"}:
        label = {
            "page_number": "PageNumber",
            "page_header": "PageHeader",
            "page_footer": "PageFooter",
        }[element.role]
        text = escape(element.display_text, quote=True).replace("--", "&#45;&#45;")
        return f'<!-- {label}="{text}" -->'
    if element.role == "heading":
        return "#" * (element.heading_level or 2) + " " + escape_markdown(element.display_text)
    if not element.spans:
        return escape_markdown(element.display_text)
    pieces = []
    for span in element.spans:
        leading = span.text[: len(span.text) - len(span.text.lstrip())]
        text = escape_markdown(span.text.lstrip())
        marker = ("**" if span.bold else "") + ("*" if span.italic else "")
        pieces.append(leading + marker + text + marker)
    return "".join(pieces)


def render(document: Document, spec: ExportSpec) -> str:
    if document.provider_schema is not None:
        if document.provider_schema == "document_collection":
            from .backends.collection import render_provider
        elif document.provider_schema == "glmocr_sdk":
            from .backends.glm import render_provider
        elif document.provider_schema == "paddleocr_vl":
            from .backends.paddle import render_provider
        else:
            from .backends.docling import render_provider

        return render_provider(document, spec)
    if spec.format == "json":
        if spec.view in {None, "layout"}:
            return document.model_dump_json(indent=2) + "\n"
        output = {
            "schema_version": document.schema_version,
            "view": spec.view,
            "text_policy": "normalized_when_available",
            "source_sha256": document.source_sha256,
            "status": document.status,
            "extraction_scope": document.extraction_scope,
            "reading_order": document.reading_order,
            "page_count": document.page_count,
            "selected_page_numbers": document.selected_page_numbers,
            "manifest": document.manifest,
            "pages": [],
            "omissions": ["word_evidence"],
        }
        for page in document.pages:
            item = {
                "index": page.index,
                "status": page.status,
                "issues": [issue.model_dump(mode="json") for issue in page.issues],
            }
            if spec.view == "text":
                item["text"] = "\n".join(
                    table_text(element)
                    if isinstance(element, Table)
                    else element.text
                    if isinstance(element, VisualElement)
                    else element.display_text
                    for element in content_elements(page)
                )
            else:
                item.update(
                    width=page.width,
                    height=page.height,
                    coordinate_space=page.coordinate_space,
                    reading_order=page.reading_order,
                    structure_method=page.structure_method,
                )
                item["elements"] = [
                    structured_element(element) for element in content_elements(page)
                ]
            output["pages"].append(item)
        if spec.view == "text":
            output["omissions"].append("geometry")
            output["omissions"].append("element_boundaries_and_ids")
            output["omissions"].append("normalization_evidence")
            output["omissions"].append("table_topology_and_spans")
            output["omissions"].append("header_relationships")
        return json.dumps(output, ensure_ascii=False, indent=2) + "\n"
    pages = []
    for page in document.pages:
        lines = [
            table_markdown(element)
            if isinstance(element, Table)
            else (
                f"![Extracted figure]({element.data_uri})"
                if element.type == "figure" and element.data_uri
                else escape_markdown(element.text)
            )
            if isinstance(element, VisualElement)
            else text_markdown(element)
            for element in content_elements(page)
        ]
        if spec.format == "markdown":
            pages.append(
                f"<!-- page {page.index + 1}; status {page.status} -->\n\n" + "\n\n".join(lines)
            )
    return "\n\n".join(pages) + "\n"
