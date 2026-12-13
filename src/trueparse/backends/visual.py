"""Model-backed document pipeline with native evidence retention and bounded fallbacks."""

import base64
import io
import math

from ..exceptions import PartialResultError
from ..ir import Issue, VisualElement
from ..reconstruction.layout import reconstruct_layout
from ..status import document_status
from .inference import DocLayoutDetector
from .native import NativeBackend


def render_page(pdf_page, max_pixels):
    # The common IR uses MediaBox coordinates. PDFium otherwise renders CropBox,
    # which would incorrectly stretch cropped detections over the full page.
    media = pdf_page.get_mediabox(fallback_ok=False)
    if media is None:
        raise ValueError("Cannot establish render coordinate frame")
    pdf_page.set_cropbox(*media)
    width, height = pdf_page.get_size()
    scale = min(2.0, math.sqrt(max_pixels / max(1, width * height)))
    bitmap = pdf_page.render(scale=scale)
    try:
        image = bitmap.to_pil().copy()
    finally:
        bitmap.close()
    return image


def record_failure(page, code, message):
    page.issues.append(Issue(code=code, message=message, page_index=page.index))
    if page.status != "failed":
        page.status = "partial"


class VisionBackend:
    def __init__(self, config, profile, runtime_cache=None):
        self.config = config
        self.profile = profile
        self.runtime_cache = runtime_cache

    def _acquire(self, name, factory):
        return self.runtime_cache.acquire(name, factory) if self.runtime_cache else factory()

    def parse(self, source, *, page_numbers=None):
        import pypdfium2 as pdfium

        result = NativeBackend(self.config.model_copy(update={"errors": "continue"})).parse(
            source, page_numbers=page_numbers
        )
        detector = None
        try:
            try:
                detector = self._acquire("doclayout-yolo", lambda: DocLayoutDetector(self.profile))
            except Exception as error:
                for page in result.document.pages:
                    record_failure(
                        page,
                        "LAYOUT_MODEL_FAILED",
                        f"Detector unavailable ({type(error).__name__}); native evidence retained.",
                    )
            with pdfium.PdfDocument(source) as pdf:
                for page in result.document.pages:
                    if detector is None:
                        continue
                    try:
                        pdf_page = pdf[page.index]
                        try:
                            image = render_page(pdf_page, self.config.render_max_pixels)
                        finally:
                            pdf_page.close()
                    except Exception as error:
                        record_failure(
                            page,
                            "MODEL_RENDER_FAILED",
                            f"Page rendering failed ({type(error).__name__}); native evidence retained.",
                        )
                        continue
                    try:
                        try:
                            detections = detector.detect(image)
                        except Exception as error:
                            record_failure(
                                page,
                                "LAYOUT_DETECTION_FAILED",
                                f"Detection failed ({type(error).__name__}); native evidence retained.",
                            )
                            detections = []
                        for index, detection in enumerate(detections[:100]):
                            x0, y0, x1, y1 = detection["bbox"]
                            x0, x1 = max(0, int(x0)), min(image.width, math.ceil(x1))
                            y0, y1 = max(0, int(y0)), min(image.height, math.ceil(y1))
                            if x1 <= x0 or y1 <= y0:
                                continue
                            bbox = (
                                x0 * page.width / image.width,
                                y0 * page.height / image.height,
                                x1 * page.width / image.width,
                                y1 * page.height / image.height,
                            )
                            words = [
                                word.index
                                for word in page.words
                                if bbox[0] <= (word.bbox[0] + word.bbox[2]) / 2 < bbox[2]
                                and bbox[1] <= (word.bbox[1] + word.bbox[3]) / 2 < bbox[3]
                            ]
                            label = detection["label"]
                            element = VisualElement(
                                id=f"{result.document.source_sha256}:p{page.index}:visual{index}",
                                type="layout_region",
                                role=label,
                                bbox=bbox,
                                method="doclayout-yolo",
                                source_word_indices=words,
                                selected=False,
                                details={"detector_score": detection["score"]},
                            )
                            if label == "figure" or (label == "abandon" and not words):
                                element.type = "figure"
                                element.selected = self.config.image_assets != "off"
                                if self.config.image_assets == "embedded":
                                    with (
                                        image.crop((x0, y0, x1, y1)) as crop,
                                        io.BytesIO() as buffer,
                                    ):
                                        crop.save(buffer, format="PNG")
                                        element.data_uri = (
                                            "data:image/png;base64,"
                                            + base64.b64encode(buffer.getvalue()).decode()
                                        )
                            page.visual_elements.append(element)
                        if len(detections) > 100:
                            page.issues.append(
                                Issue(
                                    code="MODEL_REGION_LIMIT",
                                    message="Region budget exceeded; page needs review.",
                                    page_index=page.index,
                                )
                            )
                        # A detector cannot establish complete coverage: preserve an explicit review requirement.
                        page.issues.append(
                            Issue(
                                code="MODEL_COVERAGE_UNVERIFIED",
                                message="Model regions and native alternatives retained; complete visual coverage is not certified.",
                                page_index=page.index,
                            )
                        )
                        page.status = (
                            "partial"
                            if page.status != "failed"
                            or any(e.selected for e in page.visual_elements)
                            or page.tables
                            else page.status
                        )
                    finally:
                        image.close()
                    reconstruct_layout(page)
        finally:
            if detector and self.runtime_cache is None:
                detector.close()
        result.document.extraction_scope = "model_assisted"
        result.document.status = document_status(result.document.pages)
        if result.document.status != "complete" and self.config.errors == "strict":
            raise PartialResultError(result)
        return result
