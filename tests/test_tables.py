import io
import json

import pytest
from pydantic import ValidationError
from reportlab.pdfgen.canvas import Canvas

from trueparse import ExportSpec, ParseConfig, Parser
from trueparse.ir import Table


def ruled_pdf(merged=False, *, bold_header=False, bold_body=False, first_row=("Metric", "USD")):
    buffer = io.BytesIO()
    canvas = Canvas(buffer, pagesize=(612, 792), invariant=1)
    canvas.drawString(72, 760, "Results")
    for y in (720, 680, 640):
        canvas.line(72, y, 432, y)
    for x in (72, 432):
        canvas.line(x, 640, x, 720)
    canvas.line(252, 640, 252, 680 if merged else 720)
    canvas.setFont("Helvetica-Bold" if bold_header else "Helvetica", 12)
    canvas.drawString(80, 700, "Combined" if merged else first_row[0])
    if not merged:
        canvas.drawString(260, 700, first_row[1])
    canvas.setFont("Helvetica-Bold" if bold_body else "Helvetica", 12)
    canvas.drawString(80, 660, "Loss")
    canvas.drawString(260, 660, "(1,234.50)")
    canvas.drawString(72, 600, "End of report")
    canvas.save()
    return buffer.getvalue()


def test_strict_retains_table_after_header_inference_warning(monkeypatch):
    from trueparse import IssueSeverity

    def inconsistent(*args):
        raise ValueError("ambiguous header")

    monkeypatch.setattr("trueparse.backends.native.infer_headers", inconsistent)
    with Parser(ParseConfig(errors="strict")) as parser:
        result = parser.parse(ruled_pdf())
    assert result.status == result.document.pages[0].status == "complete"
    assert result.issues[0].severity == IssueSeverity.WARNING
    assert result.issues[0].code == "TABLE_HEADERS_UNRESOLVED"
    assert result.document.pages[0].tables[0].cells[-1].display_text == "(1,234.50)"


def test_ruled_cells_provenance_and_exports():
    result = Parser().parse(ruled_pdf())
    page = result.document.pages[0]
    assert len(page.tables) == 1
    table = page.tables[0]
    assert (table.row_count, table.column_count) == (2, 2)
    assert [c.display_text for c in table.cells] == ["Metric", "USD", "Loss", "(1,234.50)"]
    assert table.header_status == "not_inferred"
    assert table.source_block_ids
    assert (
        sorted(i for c in table.cells for i in c.source_word_indices) == table.source_word_indices
    )
    markdown = result.render(ExportSpec(format="markdown"))
    assert "| Column 1 | Column 2 |" in markdown
    assert markdown.count("1,234") == 1
    assert "Results" in markdown and "End of report" in markdown
    structured = json.loads(result.render(ExportSpec(view="structured")))
    elements = structured["pages"][0]["elements"]
    assert [e["type"] for e in elements] == ["text", "table", "text"]
    assert elements[1]["cells"][0]["bbox"] == list(table.cells[0].bbox)
    text = json.loads(result.render(ExportSpec(view="text")))["pages"][0]["text"]
    assert text.count("(1,234.50)") == 1


def test_merged_cells_are_preserved_once():
    result = Parser().parse(ruled_pdf(merged=True))
    table = result.document.pages[0].tables[0]
    assert table.cells[0].col_span == 2
    assert len(table.cells) == 3
    markdown = result.render(ExportSpec(format="markdown"))
    assert "merged cells" in markdown
    assert markdown.count("Combined") == 1


def test_markdown_tabs_and_csv_formulas():
    import csv

    with Parser() as parser:
        result = parser.parse(ruled_pdf())
    table = result.document.pages[0].tables[0]
    table.cells[0].raw_text = "One\tTwo"
    table.cells[1].raw_text = "=1+1"
    row = next(
        line
        for line in result.render(ExportSpec(format="markdown")).splitlines()
        if "One Two" in line
    )
    assert row.count("|") == 3
    rendered = result.render(ExportSpec(format="csv"))
    rows = list(csv.reader(io.StringIO(rendered)))
    assert rows[0] == ["One\tTwo", "'=1+1"]
    table.cells[1].raw_text = "-123.45"
    assert next(csv.reader(io.StringIO(result.render(ExportSpec(format="csv")))))[1] == "-123.45"


def test_table_id_is_portable_as_export_filename(tmp_path):
    with Parser() as parser:
        result = parser.parse(ruled_pdf())
    table = result.document.pages[0].tables[0]
    destination = result.export(
        ExportSpec(format="csv", table_id=table.id), tmp_path / f"{table.id}.csv"
    )
    assert destination.is_file()


def test_xlsx_preserves_merged_cells_and_literal_values(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    with Parser() as parser:
        result = parser.parse(ruled_pdf(merged=True))
    cells = result.document.pages[0].tables[0].cells
    cells[0].raw_text = "=1+1"
    cells[1].raw_text = "000123"
    output = result.export(ExportSpec(format="xlsx"), tmp_path / "tables.xlsx")
    workbook = openpyxl.load_workbook(output)
    try:
        sheet = workbook.active
        assert str(sheet.merged_cells) == "A1:B1"
        assert (sheet["A1"].value, sheet["A1"].data_type) == ("=1+1", "s")
        assert sheet["A2"].value == "000123"
    finally:
        workbook.close()


def test_table_processing_can_be_disabled():
    result = Parser(ParseConfig(tables="off")).parse(ruled_pdf())
    assert result.document.extraction_scope == "native_text_only"
    assert result.document.pages[0].tables == []
    assert "Column 1" not in result.render(ExportSpec(format="markdown"))


def test_prose_is_not_a_table(pdf_bytes):
    assert all(not page.tables for page in Parser().parse(pdf_bytes).document.pages)


def test_table_reuses_verified_letter_joins_without_crossing_cell_boundaries():
    from types import SimpleNamespace

    from trueparse.ir import GlyphJoin, Page, TextBlock, Word
    from trueparse.reconstruction.numbers import numeric_context
    from trueparse.reconstruction.tables import reconstruct_table

    words = [
        Word(index=0, text="H", bbox=(1, 11, 2, 12)),
        Word(index=1, text="eadcount", bbox=(3, 11, 9, 12)),
        Word(index=2, text="Value", bbox=(11, 11, 18, 12)),
    ]
    edit = GlyphJoin(
        kind="zero_width_letter_join",
        source_word_indices=[0, 1],
        raw_text="H eadcount",
        normalized_text="Headcount",
        font_name="Test",
        font_size=9,
        observed_advance=2,
        inferred_letter_width=2,
    )
    crossing = edit.model_copy(update={"source_word_indices": [1, 2]})
    page = Page(
        index=0,
        width=20,
        height=20,
        rotation=0,
        words=words,
        blocks=[
            TextBlock(
                id="line",
                raw_text="H eadcount Value",
                bbox=(1, 11, 18, 12),
                source_word_indices=[0, 1, 2],
                normalizations=[edit, crossing],
            )
        ],
    )
    native_words = [
        {
            "index": w.index,
            "text": w.text,
            "x0": w.bbox[0],
            "top": w.bbox[1],
            "x1": w.bbox[2],
            "bottom": w.bbox[3],
        }
        for w in words
    ]
    table = reconstruct_table(
        SimpleNamespace(cells=[(0, 0, 10, 10), (10, 0, 20, 10), (0, 10, 10, 20), (10, 10, 20, 20)]),
        page,
        native_words,
        [],
        [],
        numeric_context([]),
        1,
        (0, 0),
        "table",
    )
    assert table.cells[2].raw_text == "H eadcount"
    assert table.cells[2].display_text == "Headcount"
    assert table.cells[2].normalizations == [edit]
    assert table.cells[3].display_text == "Value"
    assert table.cells[3].normalizations == []
    assert Table.model_validate_json(table.model_dump_json()) == table


def test_sparse_grid_abstains_and_preserves_text():
    buffer = io.BytesIO()
    canvas = Canvas(buffer, pagesize=(612, 792))
    for x in range(72, 433, 60):
        canvas.line(x, 400, x, 700)
    for y in range(400, 701, 50):
        canvas.line(72, y, 432, y)
    canvas.drawString(80, 675, "First")
    canvas.drawString(140, 675, "Second")
    canvas.save()
    result = Parser().parse(buffer.getvalue())
    assert not result.document.pages[0].tables
    assert "TABLE_STRUCTURE_UNRESOLVED" in [i.code for i in result.document.pages[0].issues]
    assert "First" in result.render(ExportSpec(format="markdown"))


def test_header_links_and_source_markdown_headers():
    result = Parser().parse(ruled_pdf(bold_header=True))
    table = result.document.pages[0].tables[0]
    metric, currency, label, value = table.cells
    assert table.header_status == "heuristic" and table.header_rows == [0]
    assert metric.role == currency.role == "column_header"
    assert label.role == "row_header"
    assert value.role == "data"
    assert value.column_header_ids == [currency.id]
    assert value.row_header_ids == [label.id]
    assert label.column_header_ids == [metric.id]
    assert table.header_evidence.font_names == ["Helvetica-Bold"]
    markdown = result.render(ExportSpec(format="markdown"))
    assert "| Metric | USD |" in markdown
    assert "Column 1" not in markdown
    assert markdown.count("Metric") == 1


def test_header_inference_can_be_disabled():
    result = Parser(ParseConfig(table_headers="off")).parse(ruled_pdf(bold_header=True))
    assert result.document.pages[0].tables[0].header_status == "not_inferred"
    assert "Column 1" in result.render(ExportSpec(format="markdown"))


@pytest.mark.parametrize(
    "options",
    [
        {"bold_header": True, "bold_body": True},
        {"bold_header": True, "first_row": ("Loss", "100")},
        {"bold_header": True, "first_row": ("India", "2025")},
        {"bold_header": True, "merged": True},
    ],
)
def test_ambiguous_or_value_rows_are_not_headers(options):
    table = Parser().parse(ruled_pdf(**options)).document.pages[0].tables[0]
    assert table.header_status == "not_inferred"


def test_multilevel_headers_and_rowspan():
    buffer = io.BytesIO()
    canvas = Canvas(buffer, pagesize=(612, 792), invariant=1)
    for y in (720, 660, 630):
        canvas.line(72, y, 512, y)
    canvas.line(192, 690, 512, 690)
    for x in (72, 192, 512):
        canvas.line(x, 630, x, 720)
    canvas.line(352, 630, 352, 690)
    canvas.setFont("Helvetica-Bold", 12)
    for x, y, text in (
        (80, 700, "Metric"),
        (200, 700, "FY2026"),
        (200, 670, "Actual"),
        (360, 670, "Budget"),
    ):
        canvas.drawString(x, y, text)
    canvas.setFont("Helvetica", 12)
    for x, text in ((80, "Revenue"), (200, "100"), (360, "200")):
        canvas.drawString(x, 640, text)
    canvas.save()
    table = Parser().parse(buffer.getvalue()).document.pages[0].tables[0]
    cells = {cell.display_text: cell for cell in table.cells}
    assert table.header_rows == [0, 1]
    assert cells["Metric"].row_span == 2
    assert cells["FY2026"].col_span == 2
    assert cells["Actual"].column_header_ids == [cells["FY2026"].id]
    assert cells["100"].column_header_ids == [cells["FY2026"].id, cells["Actual"].id]
    assert cells["100"].row_header_ids == [cells["Revenue"].id]


@pytest.mark.parametrize(
    "mutation", ["missing", "wrong_column", "wrong_role", "duplicate", "self", "duplicate_id"]
)
def test_invalid_header_links_are_rejected(mutation):
    table = Parser().parse(ruled_pdf(bold_header=True)).document.pages[0].tables[0].model_dump()
    value = table["cells"][3]
    if mutation == "missing":
        value["column_header_ids"] = ["does-not-exist"]
    elif mutation == "wrong_column":
        value["column_header_ids"] = [table["cells"][0]["id"]]
    elif mutation == "wrong_role":
        value["column_header_ids"] = [table["cells"][2]["id"]]
    elif mutation == "duplicate":
        value["column_header_ids"] *= 2
    elif mutation == "self":
        value["row_header_ids"] = [value["id"]]
    else:
        value["id"] = table["cells"][2]["id"]
    with pytest.raises(ValidationError):
        Table.model_validate(table)


@pytest.mark.parametrize("mutation", ["overlap", "missing", "outside", "duplicate_word"])
def test_invalid_topology_is_rejected(mutation):
    table = Parser().parse(ruled_pdf()).document.pages[0].tables[0].model_dump()
    if mutation == "overlap":
        table["cells"][1]["column"] = 0
    elif mutation == "missing":
        table["cells"].pop()
    elif mutation == "outside":
        table["cells"][0]["col_span"] = 4
    else:
        table["cells"][1]["source_word_indices"] = table["cells"][0]["source_word_indices"]
    with pytest.raises(ValidationError):
        Table.model_validate(table)
