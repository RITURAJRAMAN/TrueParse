"""Unified native-first OCR router using single-pass PDFium rendering and batched recognition."""

from __future__ import annotations

import math
from contextlib import closing
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    import numpy as np

from ..config import ParseConfig
from ..input import open_pdfium, read_pdf
from ..ir import Document, Issue, Page
from ..result import ParseResult
from ..status import document_status
from .ocr_codec import build_ocr_document
from .recognizer import OCRPageResult, PageImage, Recognizer

OCR_SIGNALS = frozenset({"IMAGE_CONTENT_NOT_PARSED", "NON_TEXT_CONTENT", "UNMAPPED_GLYPH"})
MIN_USABLE_ALNUM = 24


def needs_ocr(page: Page) -> bool:
    """Return True when a native page lacks usable embedded text or has CID/image issues."""
    codes = {issue.code for issue in page.issues}
    if page.status == "failed" or "UNMAPPED_GLYPH" in codes:
        return True
    usable = sum(char.isalnum() for word in page.words for char in word.text)
    return usable < MIN_USABLE_ALNUM and bool(codes & OCR_SIGNALS)


def _bitmap_to_rgb(bitmap) -> np.ndarray:
    """Convert a pypdfium2 bitmap directly into a contiguous RGB uint8 array."""
    import numpy as np

    mode = str(getattr(bitmap, "mode", "") or "").upper()
    raw = bitmap.to_numpy()
    if raw.ndim == 2:
        return np.ascontiguousarray(np.repeat(raw[..., None], 3, axis=2))
    if mode in {"RGB", "RGBA", "RGBX"}:
        return np.ascontiguousarray(raw[..., :3])
    # Default pypdfium2 output on Windows/Linux is BGR / BGRA / BGRX.
    return np.ascontiguousarray(raw[..., :3][..., ::-1])


def render_page_images(
    content: bytes,
    pages: list[Page],
    *,
    dpi: int,
    max_pixels: int,
) -> list[PageImage]:
    """Render each candidate PDF page exactly once to an RGB uint8 ``PageImage``."""
    if not pages:
        return []
    pdf = open_pdfium(content)
    rendered: list[PageImage] = []
    with closing(pdf):
        for page in pages:
            pdf_page = pdf[page.index]
            try:
                width_pt, height_pt = pdf_page.get_size()
                rotation = int(pdf_page.get_rotation() or 0)
                area = max(1.0, float(width_pt) * float(height_pt))
                scale = min(float(dpi) / 72.0, math.sqrt(float(max_pixels) / area))
                scale = max(scale, 0.1)
                bitmap = pdf_page.render(scale=scale)
                try:
                    rgb = _bitmap_to_rgb(bitmap)
                finally:
                    close_bm = getattr(bitmap, "close", None)
                    if callable(close_bm):
                        close_bm()
            finally:
                close_pg = getattr(pdf_page, "close", None)
                if callable(close_pg):
                    close_pg()
            rendered.append(
                PageImage(
                    page_number=page.index + 1,
                    page_index=page.index,
                    width_points=float(page.width or width_pt),
                    height_points=float(page.height or height_pt),
                    rotation=rotation,
                    render_scale=float(scale),
                    rgb=rgb,
                )
            )
    return rendered


RecognizerLoader = Callable[[ParseConfig], tuple[Recognizer, str, dict]]


class OCRRouterBackend:
    """Runs ``NativeBackend`` once and batches only OCR-needed pages into one recognizer call."""

    def __init__(self, config: ParseConfig, load_recognizer: RecognizerLoader) -> None:
        self.config = config
        self.load_recognizer = load_recognizer
        self.profiles: dict = {}

    def parse(self, source, *, page_numbers: list[int] | None = None) -> ParseResult:
        from .native import NativeBackend

        content = read_pdf(source, self.config.max_file_bytes)
        native_config = self.config.model_copy(update={"errors": "continue"})
        native_result = NativeBackend(native_config).parse(content, page_numbers=page_numbers)
        document = native_result.document

        candidates = (
            list(document.pages)
            if self.config.force_ocr
            else [page for page in document.pages if needs_ocr(page)]
        )
        if not candidates:
            return native_result

        page_images = render_page_images(
            content,
            candidates,
            dpi=self.config.ocr_dpi,
            max_pixels=self.config.render_max_pixels,
        )
        recognizer, engine_name, profiles = self.load_recognizer(self.config)
        self.profiles.update(profiles)
        page_results = recognizer.parse_pages(page_images)
        results_by_number: dict[int, OCRPageResult] = {res.page_number: res for res in page_results}
        images_by_number = {img.page_number: img for img in page_images}

        # Filter out OCR results that returned no text on pages that already had clean
        # short embedded text (e.g. a digital cover page with a logo image).
        if not self.config.force_ocr:
            kept_candidates: list[Page] = []
            for page in candidates:
                number = page.index + 1
                res = results_by_number.get(number)
                codes = {issue.code for issue in page.issues}
                ocr_has_text = bool(
                    res and any((block.content_text or "").strip() for block in res.blocks)
                )
                has_clean_native = bool(page.words) and "UNMAPPED_GLYPH" not in codes
                if has_clean_native and not ocr_has_text:
                    continue
                kept_candidates.append(page)
            if not kept_candidates:
                return native_result
            candidates = kept_candidates

        # Pure OCR case: all selected pages routed through OCR -> return trueparse_ocr_v1 directly.
        if len(candidates) == len(document.pages):
            ocr_doc = build_ocr_document(
                source_sha256=document.source_sha256,
                page_count=document.page_count,
                page_images=page_images,
                page_results=page_results,
                engine_name=engine_name,
                manifest=dict(document.manifest),
                issues=list(document.issues),
            )
            return ParseResult(ocr_doc)

        candidate_numbers = {page.index + 1 for page in candidates}

        # Mixed native + OCR case: preserve native pages and wrap OCR pages in document_collection.
        entries = []
        merged_pages: list[Page] = []
        for page in document.pages:
            number = page.index + 1
            native_page_doc = document.model_copy(
                update={
                    "selected_page_numbers": [number],
                    "pages": [page],
                    "status": page.status,
                }
            )
            if number in candidate_numbers:
                img = images_by_number[number]
                res = results_by_number.get(number)
                if res is None:
                    page_issues = [
                        Issue(
                            code="OCR_PAGE_MISSING",
                            message=f"OCR engine returned no result for page {number}.",
                            page_index=page.index,
                        )
                    ]
                    res = OCRPageResult(
                        page_number=number,
                        blocks=[],
                        issues=page_issues,
                        engine_name=engine_name,
                    )
                ocr_page_doc: Document = build_ocr_document(
                    source_sha256=document.source_sha256,
                    page_count=document.page_count,
                    page_images=[img],
                    page_results=[res],
                    engine_name=engine_name,
                    manifest=dict(document.manifest),
                )
                selected_doc = ocr_page_doc
                alternatives = [native_page_doc.model_dump(mode="json")]
                reason = "force_ocr" if self.config.force_ocr else "ocr_routed"
            else:
                selected_doc = native_page_doc
                alternatives = []
                reason = "native"
            merged_pages.extend(selected_doc.pages)
            entries.append(
                {
                    "page_number": number,
                    "selected_document": selected_doc.model_dump(mode="json"),
                    "alternatives": alternatives,
                    "selection_evidence": {"reason": reason},
                }
            )

        document.pages = merged_pages
        document.status = document_status(merged_pages, document.issues)
        document.provider_schema = "document_collection"
        document.provider_document = {"primary_mode": "ocr", "pages": entries}
        document.extraction_scope = "model_assisted"
        document.reading_order = "provider_defined"
        return ParseResult(document)
