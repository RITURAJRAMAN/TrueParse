import io
import json
from collections import Counter

from reportlab.pdfgen.canvas import Canvas

from trueparse import ExportSpec, Parser
from trueparse.ir import Document
from trueparse.result import ParseResult


def columns_pdf(count=2):
    stream = io.BytesIO()
    canvas = Canvas(stream, pagesize=(612, 792))
    canvas.setFont("Helvetica-Bold", 18)
    canvas.drawString(60, 740, "Quarterly operating review")
    canvas.setFont("Helvetica", 10)
    for column in range(count):
        x = 60 + column * (490 / count)
        for row, text in enumerate(
            (
                f"Column {column + 1} begins",
                "with a continued sentence.",
                "The final line ends here.",
            )
        ):
            canvas.drawString(x, 660 - row * 13, text)
    canvas.drawString(60, 50, "Footnote at the end of the page")
    canvas.save()
    return stream.getvalue()


def test_columns_are_read_in_order_with_heading_paragraphs_and_footer():
    for count in (2, 3):
        result = Parser().parse(columns_pdf(count))
        page = result.document.pages[0]
        markdown = result.render(ExportSpec(format="markdown"))
        assert "# Quarterly operating review" in markdown
        for column in range(count):
            phrase = (
                f"Column {column + 1} begins with a continued sentence. The final line ends here."
            )
            assert phrase in markdown
        assert markdown.index("Column 1") < markdown.index("Column 2") < markdown.index("Footnote")
        assert Counter(
            i for block in page.content_blocks for i in block.source_word_indices
        ) == Counter(word.index for word in page.words)
        assert all(not ("Column 1" in b.raw_text and "Column 2" in b.raw_text) for b in page.blocks)


def test_layout_json_roundtrip_reproduces_markdown_and_structured_order():
    result = Parser().parse(columns_pdf())
    layout = result.render(ExportSpec(view="layout"))
    rebuilt = ParseResult(Document.model_validate_json(layout))
    assert rebuilt.render(ExportSpec(format="markdown")) == result.render(
        ExportSpec(format="markdown")
    )
    structured = json.loads(result.render(ExportSpec(view="structured")))
    page = structured["pages"][0]
    assert [element["id"] for element in page["elements"]] == page["reading_order"]
    assert all(element["bbox"] and element["source_word_indices"] for element in page["elements"])


def test_zero_width_letters_use_glyph_evidence_and_preserve_explicit_spaces():
    from trueparse.reconstruction.glyphs import letter_context, letter_joins

    def char(text, x, width):
        return dict(text=text, x0=x, x1=x + width, size=10, fontname="test", top=20, bottom=30)

    chars = [char("T", 0, 0), char("a", 5, 4), char(" ", 9, 2), char("T", 11, 0), char("a", 16, 4)]
    context = letter_context(chars)
    words = [
        dict(text=c["text"], index=i, chars=[c]) for i, c in enumerate(chars) if c["text"] != " "
    ]
    edits = letter_joins(words, chars, context)
    assert [edit.source_word_indices for edit in edits] == [[0, 1], [3, 4]]
    assert all(edit.normalized_text == "Ta" for edit in edits)
    assert chars[0]["x1"] == 0


def test_merged_table_html_retains_spans_and_escapes_source_markup():
    from trueparse.exporters import table_markdown
    from trueparse.reconstruction.vision_tables import reconstruct_vision_table

    table = reconstruct_vision_table(
        '<table><tr><td colspan="2">&lt;script&gt;</td></tr><tr><td>A</td><td>B</td></tr></table>',
        region_id="r",
        bbox=(0, 0, 10, 10),
    )
    markdown = table_markdown(table)
    assert '<td colspan="2">&lt;script&gt;</td>' in markdown
    assert "<script>" not in markdown
    assert markdown.count("<tr>") == 2


def test_narrative_beside_a_table_preserves_each_word_once():
    stream = io.BytesIO()
    canvas = Canvas(stream, pagesize=(612, 792))
    for x in (60, 150, 240):
        canvas.line(x, 640, x, 720)
    for y in (640, 680, 720):
        canvas.line(60, y, 240, y)
    for y, label in ((700, "Metric"), (660, "Total")):
        canvas.drawString(65, y, label)
        canvas.drawRightString(236, y, "USD")
        canvas.drawString(244, y, "Narrative beside the grid")
    canvas.save()
    result = Parser().parse(stream.getvalue())
    page = result.document.pages[0]
    assert len(page.tables) == 1
    owned = [i for table in page.tables for i in table.source_word_indices]
    owned += [i for block in page.content_blocks for i in block.source_word_indices]
    assert Counter(owned) == Counter(word.index for word in page.words)
    assert result.render(ExportSpec(format="markdown")).count("Narrative") == 2


def test_vision_table_can_replace_native_lines_only_with_full_word_coverage():
    import pytest

    from trueparse.ir import Word
    from trueparse.reconstruction.vision_tables import bind_native_words, reconstruct_vision_table

    table = reconstruct_vision_table(
        "<table><tr><td>Metric</td><td>USD</td></tr><tr><td>Total</td><td>100</td></tr></table>",
        region_id="r",
        bbox=(0, 0, 100, 100),
    )
    words = [
        Word(index=i, text=text, bbox=(i % 2 * 50, i // 2 * 50, i % 2 * 50 + 30, i // 2 * 50 + 10))
        for i, text in enumerate(("Metric", "USD", "Total", "100"))
    ]
    bound = bind_native_words(table, words)
    assert bound.source_word_indices == [0, 1, 2, 3]
    assert bound.cells[0].bbox == words[0].bbox
    swapped = table.model_copy(deep=True)
    swapped.cells[0].raw_text, swapped.cells[1].raw_text = (
        swapped.cells[1].raw_text,
        swapped.cells[0].raw_text,
    )
    with pytest.raises(ValueError, match="geometry"):
        bind_native_words(swapped, words)
    with pytest.raises(ValueError, match="differs"):
        bind_native_words(table, words[:-1])
    with pytest.raises(ValueError, match="omits"):
        bind_native_words(table, [*words, Word(index=4, text="extra", bbox=(0, 90, 30, 100))])


def test_inline_styles_are_preserved_in_json_and_markdown():
    stream = io.BytesIO()
    canvas = Canvas(stream)
    canvas.setFont("Helvetica", 12)
    canvas.drawString(72, 720, "Normal")
    canvas.setFont("Helvetica-Bold", 12)
    canvas.drawString(116, 720, "bold")
    canvas.setFont("Helvetica-Oblique", 12)
    canvas.drawString(145, 720, "italic")
    canvas.save()
    result = Parser().parse(stream.getvalue())
    markdown = result.render(ExportSpec(format="markdown"))
    assert "**bold**" in markdown and "*italic*" in markdown
    block = result.document.pages[0].content_blocks[0]
    assert "".join(span.text for span in block.spans) == block.display_text


def test_narrow_columns_respect_full_width_section_dividers():
    stream = io.BytesIO()
    canvas = Canvas(stream, pagesize=(612, 792))
    canvas.setFont("Helvetica", 10)
    for label, y in (("First", 650), ("Second", 380)):
        for row in range(8):
            canvas.drawRightString(
                296, y - row * 13, f"{label} left content covers this separate column."
            )

            canvas.drawString(304, y - row * 13, f"{label} right content stays in this column.")
    canvas.line(60, 420, 552, 420)
    canvas.save()
    result = Parser().parse(stream.getvalue())
    text = json.loads(result.render(ExportSpec(view="text")))["pages"][0]["text"]
    assert (
        text.index("First left")
        < text.index("First right")
        < text.index("Second left")
        < text.index("Second right")
    )
    assert result.document.pages[0].column_gutters
    assert result.document.pages[0].horizontal_rules
    assert not any(
        "left" in block.display_text and "right" in block.display_text
        for block in result.document.pages[0].content_blocks
    )


def test_model_table_binding_handles_tokenization_without_changing_values():
    import pytest

    from trueparse.ir import Word
    from trueparse.reconstruction.vision_tables import bind_native_words, reconstruct_vision_table

    words = [
        Word(index=i, text=text, bbox=(i * 20, 0, i * 20 + 15, 10))
        for i, text in enumerate(("TCS\u2019", "Revenue(%)", "1,234"))
    ]
    table = reconstruct_vision_table(
        "<table><tr><td>TCS'</td><td>Revenue (%)</td><td>1,234</td></tr></table>",
        region_id="r",
        bbox=(0, 0, 100, 20),
    )
    bound = bind_native_words(table, words)
    assert bound.source_word_indices == [0, 1, 2]
    changed = table.model_copy(deep=True)
    changed.cells[-1].raw_text = "1,235"
    with pytest.raises(ValueError):
        bind_native_words(changed, words)
