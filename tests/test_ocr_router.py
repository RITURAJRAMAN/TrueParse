"""Phase 2 tests for unified ocr mode, OCRRouterBackend, and RuntimeCache reuse."""

# ruff: noqa: E402

from __future__ import annotations

import io
import json

import pytest
from PIL import Image
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

pytest.importorskip("numpy")
pytest.importorskip("pypdfium2")

from trueparse import ExportSpec, ParseConfig, Parser
from trueparse.backends.ocr_router import OCRRouterBackend, needs_ocr
from trueparse.backends.recognizer import OCRBlock, OCRPageResult, PageImage
from trueparse.ir import Document, Issue, Page
from trueparse.models import RuntimeCache


def _make_mixed_pdf() -> bytes:
    """Page 1: born-digital text; Page 2: image-only; Page 3: image-only."""
    output = io.BytesIO()
    canvas = Canvas(output)
    canvas.drawString(
        72, 720, "This is a clean born-digital financial statement page with plenty of text."
    )
    canvas.showPage()
    with Image.new("RGB", (64, 64), "white") as image:
        canvas.drawImage(ImageReader(image), 40, 400, width=200, height=200)
    canvas.showPage()
    with Image.new("RGB", (64, 64), "white") as image:
        canvas.drawImage(ImageReader(image), 40, 400, width=200, height=200)
    canvas.save()
    return output.getvalue()


def _make_scanned_pdf(page_count: int = 2) -> bytes:
    output = io.BytesIO()
    canvas = Canvas(output)
    for idx in range(page_count):
        with Image.new("RGB", (64, 64), "white") as image:
            canvas.drawImage(ImageReader(image), 40, 400, width=200, height=200)
        if idx < page_count - 1:
            canvas.showPage()
    canvas.save()
    return output.getvalue()


class _RecordingRecognizer:
    engine_name = "fake_onnx"

    def __init__(self):
        self.calls: list[list[PageImage]] = []
        self.closed = False

    def parse_pages(self, pages: list[PageImage]) -> list[OCRPageResult]:
        self.calls.append(list(pages))
        return [
            OCRPageResult(
                page_number=page.page_number,
                blocks=[
                    OCRBlock(
                        id=f"p{page.page_number}_b0",
                        index=0,
                        label="text",
                        bbox_pixels=(10.0, 20.0, 100.0, 50.0),
                        bbox_points=(5.0, 10.0, 50.0, 25.0),
                        confidence=0.99,
                        content_markdown=f"OCR text for page {page.page_number}",
                        content_text=f"OCR text for page {page.page_number}",
                    )
                ],
                engine_name=self.engine_name,
                elapsed_seconds=0.01,
            )
            for page in pages
        ]

    def close(self) -> None:
        self.closed = True


def test_needs_ocr_detects_cid_and_image_only():
    clean = Page(index=0, width=612, height=792, rotation=0, status="complete")
    assert not needs_ocr(clean)

    cid = Page(
        index=1,
        width=612,
        height=792,
        rotation=0,
        status="partial",
        issues=[Issue(code="UNMAPPED_GLYPH", message="cid", page_index=1)],
    )
    assert needs_ocr(cid)

    image_only = Page(
        index=2,
        width=612,
        height=792,
        rotation=0,
        status="partial",
        issues=[Issue(code="IMAGE_CONTENT_NOT_PARSED", message="img", page_index=2)],
    )
    assert needs_ocr(image_only)


def test_born_digital_pdf_never_invokes_recognizer(pdf_bytes):
    recognizer = _RecordingRecognizer()

    def load_recognizer(config):
        raise AssertionError("Recognizer must not be loaded for born-digital PDFs")

    backend = OCRRouterBackend(ParseConfig(), load_recognizer)
    result = backend.parse(pdf_bytes)
    assert result.status == "complete"
    assert result.document.provider_schema is None
    assert recognizer.calls == []


def test_mixed_pdf_runs_native_once_and_batches_all_ocr_pages_once(monkeypatch):
    from trueparse.backends import native as native_mod

    native_calls = 0
    original_parse = native_mod.NativeBackend.parse

    def counting_parse(self, source, *, page_numbers=None):
        nonlocal native_calls
        native_calls += 1
        return original_parse(self, source, page_numbers=page_numbers)

    monkeypatch.setattr(native_mod.NativeBackend, "parse", counting_parse)

    recognizer = _RecordingRecognizer()
    backend = OCRRouterBackend(
        ParseConfig(),
        lambda config: (recognizer, recognizer.engine_name, {}),
    )
    mixed = _make_mixed_pdf()
    result = backend.parse(mixed)

    assert native_calls == 1
    assert len(recognizer.calls) == 1
    assert [p.page_number for p in recognizer.calls[0]] == [2, 3]
    doc = result.document
    assert doc.provider_schema == "document_collection"
    assert doc.status == "complete"
    assert doc.extraction_scope == "model_assisted"

    validated = Document.model_validate_json(doc.model_dump_json())
    text_view = json.loads(result.render(ExportSpec(view="text")))
    assert "born-digital" in text_view["pages"][0]["text"]
    assert "OCR text for page 2" in text_view["pages"][1]["text"]
    assert "OCR text for page 3" in text_view["pages"][2]["text"]
    assert len(validated.pages) == 3


def test_pure_ocr_pdf_returns_trueparse_ocr_v1_directly():
    recognizer = _RecordingRecognizer()
    backend = OCRRouterBackend(
        ParseConfig(),
        lambda config: (recognizer, recognizer.engine_name, {}),
    )
    result = backend.parse(_make_scanned_pdf(page_count=2))
    assert len(recognizer.calls) == 1
    assert [p.page_number for p in recognizer.calls[0]] == [1, 2]
    assert result.document.provider_schema == "trueparse_ocr_v1"
    md = result.render(ExportSpec(format="markdown"))
    assert "OCR text for page 1" in md
    assert "OCR text for page 2" in md


def test_runtime_cache_reuses_warm_engine_across_parses(monkeypatch):
    from trueparse import api as api_mod

    created = []
    cache = RuntimeCache()

    def fake_build(mode, config, manager, runtime_cache):
        if runtime_cache.mode != "ocr:onnx":
            runtime_cache.select("ocr:onnx")

        def make():
            eng = _RecordingRecognizer()
            created.append(eng)
            return eng

        eng = runtime_cache.acquire("ocr:onnx", make)
        return (
            OCRRouterBackend(config, lambda cfg: (eng, eng.engine_name, {})),
            "ocr_router_onnx",
            {},
        )

    monkeypatch.setattr(api_mod, "build_backend", fake_build)
    scanned = _make_scanned_pdf(page_count=1)
    with Parser(ParseConfig(ocr_engine="onnx"), device="cpu", offline=True) as parser:
        parser._cache = cache
        r1 = parser.parse(scanned, mode="ocr")
        r2 = parser.parse(scanned, mode="ocr")
    assert r1.status == "complete"
    assert r2.status == "complete"
    assert len(created) == 1
    assert created[0].closed is True
    assert len(created[0].calls) == 2
    assert r1.document.manifest["backend_version"] == "4"
    assert r1.document.manifest["model_family"] == "unified_ocr"


def test_empty_ocr_preserves_short_clean_native_cover_text():
    output = io.BytesIO()
    canvas = Canvas(output)
    canvas.drawString(72, 720, "Q4 2026 Report")
    with Image.new("RGB", (200, 150), "navy") as image:
        canvas.drawImage(ImageReader(image), 72, 200, width=200, height=150)
    canvas.save()

    class _EmptyRecognizer:
        engine_name = "empty_fake"

        def parse_pages(self, pages):
            return [OCRPageResult(page_number=p.page_number, blocks=[]) for p in pages]

        def close(self):
            pass

    backend = OCRRouterBackend(ParseConfig(), lambda cfg: (_EmptyRecognizer(), "empty_fake", {}))
    result = backend.parse(output.getvalue())
    assert result.document.provider_schema is None
    text_view = json.loads(result.render(ExportSpec(view="text")))
    assert "Q4 2026 Report" in text_view["pages"][0]["text"]
