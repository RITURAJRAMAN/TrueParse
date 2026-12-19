import io

import pytest
from PIL import Image
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

from trueparse import ParseConfig, Parser
from trueparse.backends.automatic import has_text_recovery
from trueparse.exceptions import InputError, PartialResultError


def test_auto_uses_only_native_for_clean_document(pdf_bytes, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Automatic mode tried to load OCR for a clean digital PDF")

    monkeypatch.setattr("trueparse.models.ModelManager.prepare", unexpected)
    with Parser() as parser:
        result = parser.parse(pdf_bytes, mode="auto")
    assert result.status == "complete"
    assert result.document.manifest["backend"] == "native_docling_router"


def test_auto_retains_image_page_at_zero_budget():
    output = io.BytesIO()
    canvas = Canvas(output)
    with Image.new("RGB", (16, 16)) as image:
        canvas.drawImage(ImageReader(image), 20, 20)
    canvas.save()
    with Parser(ParseConfig(auto_ocr_max_pages=0)) as parser:
        result = parser.parse(output.getvalue(), mode="auto")
    assert result.status == "partial"
    assert any("page_budget" in issue.message for issue in result.issues)


def test_recovery_rejects_conflicting_amounts(pdf_bytes):
    with Parser() as parser:
        page = parser.parse(pdf_bytes, page_numbers=[1]).document.pages[0]
    assert not has_text_recovery(page, "Revenue: (1,234.50) USD Invoice")
    assert not has_text_recovery(page, "Revenue: (1,235.50) USD Invoice")


def test_native_stream_and_bounded_ordered_batch(pdf_bytes):
    with Parser() as parser:
        pages = parser.iter_pages(pdf_bytes)
        first = next(pages)
        assert first.index == 0 and first.status == "complete"
        pages.close()
        assert [page.index for page in parser.iter_pages(pdf_bytes, page_numbers=[2])] == [1]
        results = list(parser.parse_many([pdf_bytes, b"invalid", pdf_bytes], workers=2))
    assert results[0].status == results[2].status == "complete"
    assert isinstance(results[1], InputError)


def test_stream_strict_exposes_partial_page():
    output = io.BytesIO()
    canvas = Canvas(output)
    canvas.drawString(30, 700, "Complete page")
    canvas.showPage()
    with Image.new("RGB", (16, 16)) as image:
        canvas.drawImage(ImageReader(image), 20, 20)
    canvas.save()
    with Parser(ParseConfig(errors="strict")) as parser:
        pages = parser.iter_pages(output.getvalue())
        assert next(pages).status == "complete"
        with pytest.raises(PartialResultError) as error:
            next(pages)
    result = error.value.result
    assert result.status == "partial"
    assert result.document.selected_page_numbers == [2]
    assert result.document.pages[0].issues[0].code == "IMAGE_CONTENT_NOT_PARSED"
