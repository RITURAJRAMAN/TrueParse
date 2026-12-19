import csv
import io
import json
import re
from html import escape

from .config import ExportSpec
from .exceptions import ExportError
from .ir import Document, Table, VisualElement

SIGNED_AMOUNT = re.compile(r"[+-](?:[0-9]+(?:[.,][0-9]+)*|[.,][0-9]+)(?:[eE][+-]?[0-9]+)?%?")


def csv_cell(value):
    stripped = value.lstrip()
    if stripped.startswith(("=", "+", "-", "@")) and not SIGNED_AMOUNT.fullmatch(stripped):
        return "'" + value
    return value


def provider_view(document: Document, view: str) -> dict:
    """Share status and issue reporting across provider JSON views."""
    output = {
        "schema_version": document.schema_version,
        "view": view,
        "source_sha256": document.source_sha256,
        "status": document.status,
        "issues": [issue.model_dump(mode="json") for issue in document.issues],
        "page_count": document.page_count,
        "selected_page_numbers": document.selected_page_numbers,
        "provider_schema": document.provider_schema,
        "manifest": document.manifest,
    }
    if view == "structured":
        output["document"] = document.provider_document
        output["pages"] = [
            p.model_dump(mode="json", include={"index", "status", "issues"}) for p in document.pages
        ]
        output["omissions"] = []
    return output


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


def table_matrix(table):
    rows = [[""] * table.column_count for _ in range(table.row_count)]
    for cell in table.cells:
        rows[cell.row][cell.column] = cell.display_text
    return rows


def table_text(table):
    return "\n".join(
        "\t".join(value.replace("\n", " ") for value in row) for row in table_matrix(table)
    )


def export_elements(page, spec):
    return (
        element
        for element in content_elements(page)
        if spec.include_repeated_margins or not getattr(element, "repeated_margin", None)
    )


def escape_markdown(text):
    text = re.sub(r"&(?!\s)(?=(?:#[0-9]+|#x[0-9a-fA-F]+|[a-zA-Z][a-zA-Z0-9]+);)", "&amp;", text)
    text = re.sub(r"([\\`*_{}\[\]()#+!|>~])", r"\\\1", text)
    text = re.sub(r"(?m)^(\s*\d+)\.(?=\s|$)", r"\1\\.", text)
    text = re.sub(r"(?m)^(\s*)-(?=\s|$)", r"\1\\-", text)
    return text.replace("<", "&lt;")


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
    rows = [
        [value.replace("\t", " ").replace("\r", " ").replace("\n", " ") for value in row]
        for row in table_matrix(table)
    ]
    inferred = table.header_status == "heuristic" and table.header_rows == [0]
    if inferred:
        header = "| " + " | ".join(escape_markdown(value) for value in rows.pop(0)) + " |"
        note = "<!-- Source column headers inferred heuristically; see JSON for evidence. -->"
    else:
        header = "| " + " | ".join(f"Column {i + 1}" for i in range(table.column_count)) + " |"
        note = "<!-- Column labels are generated; source header roles are not inferred. -->"
    divider = "| " + " | ".join("---" for _ in range(table.column_count)) + " |"
    body = ["| " + " | ".join(escape_markdown(value) for value in row) + " |" for row in rows]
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
        "repeated_margin": element.repeated_margin,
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
    if spec.format not in {"json", "markdown"}:
        return "".join(iter_export(document, spec))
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
        output["issues"] = [issue.model_dump(mode="json") for issue in document.issues]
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
                    for element in export_elements(page, spec)
                )
            else:
                item.update(
                    width=page.width,
                    height=page.height,
                    coordinate_space=page.coordinate_space,
                    crop_bbox=page.crop_bbox,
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
            for element in export_elements(page, spec)
        ]
        if spec.format == "markdown":
            pages.append(
                f"<!-- page {page.index + 1}; status {page.status} -->\n\n" + "\n\n".join(lines)
            )
    return "\n\n".join(pages) + "\n"


def render_workbook(document: Document, spec: ExportSpec) -> bytes:
    try:
        from openpyxl import Workbook
    except ImportError as error:
        raise ExportError("Install trueparse[xlsx] to export workbooks.") from error
    if document.provider_schema is not None:
        raise ExportError("XLSX requires native tables.")
    tables = [
        table
        for page in document.pages
        for table in page.tables
        if spec.table_id is None or table.id == spec.table_id
    ]
    if not tables:
        raise ExportError("No native tables matched the XLSX export.")
    workbook = Workbook()
    workbook.remove(workbook.active)
    try:
        for index, table in enumerate(tables, 1):
            sheet = workbook.create_sheet(f"Table {index}")
            for source in table.cells:
                row, col = source.row + 1, source.column + 1
                value = source.display_text
                if len(value) > 32767:
                    raise ExportError("A table cell exceeds the XLSX text limit.")
                cell = sheet.cell(
                    row, col, re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "\ufffd", value)
                )
                cell.data_type = "s"
                if source.row_span > 1 or source.col_span > 1:
                    sheet.merge_cells(
                        start_row=row,
                        start_column=col,
                        end_row=row + source.row_span - 1,
                        end_column=col + source.col_span - 1,
                    )
        with io.BytesIO() as output:
            workbook.save(output)
            return output.getvalue()
    finally:
        workbook.close()


def iter_export(document: Document, spec: ExportSpec):
    if spec.format == "xlsx":
        raise ExportError("XLSX is binary. Use export() to write a workbook.")
    if spec.format in {"json", "markdown"}:
        yield render(document, spec)
        return
    if spec.format == "csv":
        if document.provider_schema is not None:
            raise ExportError("CSV requires a native table.")
        tables = [
            table
            for page in document.pages
            for table in page.tables
            if spec.table_id is None or table.id == spec.table_id
        ]
        if len(tables) != 1:
            raise ExportError("CSV requires exactly one table. Set table_id to select a table.")
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer)
        for row in table_matrix(tables[0]):
            writer.writerow([csv_cell(value) for value in row])
            yield buffer.getvalue()
            buffer.seek(0)
            buffer.truncate()
        return
    text_spec = ExportSpec(view="text", include_repeated_margins=spec.include_repeated_margins)
    if document.provider_schema is not None:
        pages = json.loads(render(document, text_spec))["pages"]
    else:
        pages = (
            json.loads(render(document.model_copy(update={"pages": [page]}), text_spec))["pages"][0]
            for page in document.pages
        )
    if spec.format == "html":
        yield '<!doctype html>\n<html lang="en"><meta charset="utf-8"><title>TrueParse export</title><body>\n'
        if document.provider_schema is None:
            for page in document.pages:
                yield f'<section data-page="{page.index + 1}">\n'
                for element in export_elements(page, spec):
                    if isinstance(element, Table):
                        yield "<table>\n"
                        for row in range(element.row_count):
                            yield "<tr>"
                            for cell in sorted(
                                (c for c in element.cells if c.row == row), key=lambda c: c.column
                            ):
                                tag = "th" if cell.role in {"column_header", "row_header"} else "td"
                                yield (
                                    f'<{tag} rowspan="{cell.row_span}" colspan="{cell.col_span}">'
                                    f"{escape(cell.display_text)}</{tag}>"
                                )
                            yield "</tr>\n"
                        yield "</table>\n"
                    elif isinstance(element, VisualElement):
                        yield f"<p>{escape(element.text)}</p>\n"
                    else:
                        tag = f"h{element.heading_level}" if element.heading_level else "p"
                        yield f"<{tag}>{escape(element.display_text)}</{tag}>\n"
                yield "</section>\n"
            yield "</body></html>\n"
            return
    for page in pages:
        if spec.format == "jsonl":
            yield (
                json.dumps(
                    {
                        **page,
                        "schema_version": document.schema_version,
                        "source_sha256": document.source_sha256,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        elif spec.format == "text":
            yield page["text"] + "\n\n"
        else:
            yield f'<section data-page="{page["index"] + 1}"><pre>{escape(page["text"])}</pre></section>\n'
    if spec.format == "html":
        yield "</body></html>\n"
