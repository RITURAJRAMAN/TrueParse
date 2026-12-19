import io
import json

from reportlab.pdfgen.canvas import Canvas

from trueparse import ExportSpec, ParseConfig, Parser
from trueparse.reconstruction.numbers import numeric_token


def test_numeric_formats_exclude_identifiers():
    for value in ("₹1,23,456.78", "€1.234,56", "(123.45)", "−15", "18%", "1.23E+08", "१२३"):
        assert numeric_token(value)
    for value in ("2026-12-19", "INV-000123", "12 345", "123)", "--12"):
        assert not numeric_token(value)


def test_borderless_tables_and_repeated_margins():
    stream = io.BytesIO()
    canvas = Canvas(stream, pagesize=(400, 400))
    for _ in range(3):
        canvas.drawString(20, 385, "Quarterly financial report")
        for i, label in enumerate(("Sales", "Costs", "Profit")):
            y = 260 - i * 18
            canvas.drawString(25, y, label)
            canvas.drawRightString(200, y, str(100 + i))
        canvas.showPage()
    canvas.save()
    with Parser() as parser:
        assert not parser.parse(stream.getvalue()).document.pages[0].tables
    with Parser(ParseConfig(tables="auto")) as parser:
        result = parser.parse(stream.getvalue())
    for page in result.document.pages:
        (table,) = page.tables
        assert table.method == "geometric_borderless"
        assert [cell.display_text for cell in table.cells] == [
            "Sales",
            "100",
            "Costs",
            "101",
            "Profit",
            "102",
        ]
        assert page.content_blocks[0].repeated_margin == "header"
        assert not set(table.source_word_indices).intersection(
            page.content_blocks[0].source_word_indices
        )
    assert "Quarterly financial report" in result.render(ExportSpec(format="markdown"))
    filtered = json.loads(result.render(ExportSpec(view="text", include_repeated_margins=False)))
    assert "Quarterly financial report" not in filtered["pages"][0]["text"]
    assert "Profit" in filtered["pages"][0]["text"]
