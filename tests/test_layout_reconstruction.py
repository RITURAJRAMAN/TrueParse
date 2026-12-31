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


def test_weighted_semibold_body_font_not_promoted_to_headings():
    from trueparse.ir import Page, TextBlock, Word
    from trueparse.reconstruction.layout import reconstruct_layout

    words = []
    blocks = []
    idx = 0
    for row in range(10):
        line_words = ["Section", "Title"] if row == 0 else [f"word{row}_{col}" for col in range(6)]
        font = "ABCDEF+Corp-Bold" if row == 0 else "GHIJKL+Corp-SemiBold"
        y0 = 100.0 + row * 16.0
        indices = []
        for col, text in enumerate(line_words):
            x0 = 50.0 + col * 42.0
            words.append(
                Word(
                    index=idx,
                    text=text,
                    bbox=(x0, y0, x0 + 36.0, y0 + 8.0),
                    font_name=font,
                    font_size=8.0,
                )
            )
            indices.append(idx)
            idx += 1
        blocks.append(
            TextBlock(
                id=f"p0:line{row}",
                role="line",
                raw_text=" ".join(line_words),
                bbox=(50.0, y0, 300.0, y0 + 8.0),
                source_word_indices=indices,
            )
        )
    page = Page(index=0, width=612.0, height=792.0, rotation=0, words=words, blocks=blocks)
    reconstruct_layout(page)
    roles = [(b.role, b.display_text) for b in page.content_blocks]
    assert roles[0][0] == "heading"
    assert roles[0][1] == "Section Title"
    assert all(role == "paragraph" for role, _ in roles[1:])
    assert all(not span.bold for b in page.content_blocks[1:] for span in b.spans)
