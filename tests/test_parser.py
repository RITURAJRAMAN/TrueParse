import io
import json
import socket

import pytest
from PIL import Image
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

from trueparse import ExportSpec, ParseConfig, Parser
from trueparse.exceptions import InputError, PartialResultError


def test_native_provenance_exports_and_repeatability(pdf_bytes, tmp_path):
    parser = Parser()
    result = parser.parse(pdf_bytes)
    document = result.document
    assert document.status == "complete"
    assert document.page_count == 2
    assert "(1,234.50)" in document.pages[0].blocks[0].raw_text
    assert document.pages[0].blocks[0].bbox[0] == 72
    assert 60 < document.pages[0].blocks[0].bbox[1] < 80
    assert document.model_dump() == parser.parse(pdf_bytes).document.model_dump()
    for page in document.pages:
        assert all(0 <= i < len(page.words) for b in page.blocks for i in b.source_word_indices)
    path = result.export(ExportSpec(), tmp_path / "nested" / "result.json")
    assert json.loads(path.read_text()) == document.model_dump(mode="json")
    text_json = json.loads(result.render(ExportSpec(format="json", view="text")))
    assert "Revenue" in text_json["pages"][0]["text"]
    assert "<!-- page 2" in result.render(ExportSpec(format="markdown"))


@pytest.mark.parametrize("selection", [[], [0], [3], [1, 1], [True], [1.5]])
def test_invalid_selection(pdf_bytes, selection):
    with pytest.raises(InputError):
        Parser().parse(pdf_bytes, page_numbers=selection)


def test_selection_limits_and_bad_document(pdf_bytes):
    assert Parser().parse(pdf_bytes, page_numbers=[2]).document.pages[0].index == 1
    with pytest.raises(InputError):
        Parser(ParseConfig(max_file_bytes=10)).parse(pdf_bytes)
    with pytest.raises(InputError):
        Parser(ParseConfig(max_pages=1)).parse(pdf_bytes)
    with pytest.raises(InputError):
        Parser().parse(b"not pdf")
    with pytest.raises(InputError):
        Parser().parse(b"%PDF-broken")


def test_image_is_partial_and_strict_preserves_result():
    output = io.BytesIO()
    canvas = Canvas(output)
    canvas.drawImage(ImageReader(Image.new("RGB", (30, 30), "white")), 72, 72)
    canvas.save()
    result = Parser().parse(output.getvalue())
    assert result.document.status == "partial"
    assert result.document.pages[0].issues[0].code == "IMAGE_CONTENT_NOT_PARSED"
    with pytest.raises(PartialResultError) as failure:
        Parser(ParseConfig(errors="strict")).parse(output.getvalue())
    assert failure.value.result.document.status == "partial"


def test_local_batch_continues_after_error(pdf_bytes):
    results = list(Parser().parse_many([pdf_bytes, b"broken", pdf_bytes]))
    assert results[0].document.status == results[2].document.status == "complete"
    assert isinstance(results[1], InputError)


def test_one_page_failure_preserves_other_pages(pdf_bytes, monkeypatch):
    from pdfplumber.page import Page

    original = Page.extract_words

    def sometimes_fail(page, **kwargs):
        if page.page_number == 2:
            raise ValueError("synthetic malformed page")
        return original(page, **kwargs)

    monkeypatch.setattr(Page, "extract_words", sometimes_fail)
    result = Parser().parse(pdf_bytes)
    assert result.document.status == "partial"
    assert result.document.pages[0].status == "complete"
    assert result.document.pages[1].status == "failed"
    assert result.document.pages[1].issues[0].code == "PAGE_EXTRACTION_FAILED"


def test_native_parse_makes_no_socket_connections(pdf_bytes, monkeypatch):
    def denied(*args, **kwargs):
        raise AssertionError("Parser tried to access the network")

    monkeypatch.setattr(socket.socket, "connect", denied)
    assert Parser().parse(pdf_bytes).document.status == "complete"


def test_markdown_escapes_source_html():
    output = io.BytesIO()
    canvas = Canvas(output)
    canvas.drawString(72, 720, "<script>alert(1)</script> & text")
    canvas.save()
    markdown = Parser().parse(output.getvalue()).render(ExportSpec(format="markdown"))
    assert "<script>" not in markdown
    assert "&lt;script" in markdown
    assert "&amp; text" in markdown


@pytest.mark.parametrize("unit", ["invalid", float("nan"), 0])
def test_bad_page_metadata_does_not_abort_later_pages(monkeypatch, unit):
    import io

    import pdfplumber
    from reportlab.pdfgen.canvas import Canvas

    from trueparse import ParseConfig, Parser
    from trueparse.exceptions import PartialResultError

    stream = io.BytesIO()
    canvas = Canvas(stream)
    canvas.drawString(72, 720, "First page")
    canvas.showPage()
    canvas.drawString(72, 720, "Second page")
    canvas.save()
    original = pdfplumber.open

    def malformed(*args, **kwargs):
        pdf = original(*args, **kwargs)
        pdf.pages[0].page_obj.attrs["UserUnit"] = unit
        return pdf

    monkeypatch.setattr(pdfplumber, "open", malformed)
    result = Parser().parse(stream.getvalue())
    assert result.document.pages[0].status == "failed"
    assert result.document.pages[1].status == "complete"
    assert result.document.status == "partial"
    with pytest.raises(PartialResultError):
        Parser(ParseConfig(errors="strict")).parse(stream.getvalue())


def test_incompatible_table_policy_fails_before_model_preparation(pdf_bytes):
    import pytest

    from trueparse import ParseConfig, Parser
    from trueparse.exceptions import InputError

    with Parser(ParseConfig(tables="off"), offline=True) as parser:
        for mode in ("paddleocr", "glmocr"):
            with pytest.raises(InputError, match="cannot disable table"):
                parser.parse(pdf_bytes, mode=mode)
