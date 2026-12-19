"""Native text, numeric repair and ruled tables with conservative header inference.

OCR is outside this backend's scope; geometric structure remains heuristic.
"""

import hashlib
import io
import json
import logging
import math
from contextlib import closing, contextmanager
from importlib.metadata import version
from pathlib import Path

from ..config import ParseConfig
from ..exceptions import EncryptedDocumentError, InvalidDocumentError
from ..geometry import crop_in_native_frame, intersection, native_box
from ..input import read_pdf, select_pages
from ..ir import Document, Issue, Page, TextBlock, Word
from ..reconstruction.borderless import borderless_grids
from ..reconstruction.glyphs import (
    apply_word_joins,
    embedded_font_widths,
    letter_context,
    letter_joins,
)
from ..reconstruction.headers import infer_headers
from ..reconstruction.layout import (
    horizontal_rules,
    mark_repeated_margins,
    reconstruct_layout,
    split_line_words,
)
from ..reconstruction.numbers import numeric_context, reconstruct_numeric_line
from ..reconstruction.partial_rules import partial_rule_grids
from ..reconstruction.tables import link_continued_tables, reconstruct_table
from ..result import ParseResult
from ..status import document_status, page_status
from .font_decoding import EmbeddedFontManager
from .native_visibility import load_layout

logger = logging.getLogger(__name__)


class NativeBackend:
    def __init__(self, config: ParseConfig | None = None):
        self.config = config or ParseConfig()

    @contextmanager
    def _document_pages(self, content, digest, page_numbers):
        import pdfplumber
        from pdfminer.pdfdocument import PDFEncryptionError
        from pdfplumber.utils.exceptions import PdfminerException

        try:
            pdf = pdfplumber.open(io.BytesIO(content))
        except (ValueError, PdfminerException) as error:
            if isinstance(error, PDFEncryptionError) or isinstance(
                error.__context__, PDFEncryptionError
            ):
                raise EncryptedDocumentError(
                    "The PDF requires a password or uses unsupported encryption."
                ) from error
            raise InvalidDocumentError("Cannot open PDF.") from error
        font_manager = EmbeddedFontManager()
        with pdf, closing(font_manager):
            pdf.rsrcmgr = font_manager
            try:
                count = len(pdf.pages)
            except Exception as error:
                raise InvalidDocumentError("Cannot read PDF page inventory.") from error
            selected = select_pages(count, self.config.max_pages, page_numbers)
            with closing(self._extract_pages(pdf, font_manager, selected, digest)) as pages:
                yield count, selected, font_manager, pages

    def _extract_pages(self, pdf, font_manager, selected, digest):
        font_metric_cache = {}
        for number in selected:
            native = pdf.pages[number - 1]
            # Keep a failed-page record even when its metadata cannot be read.
            page = Page(index=number - 1, width=0, height=0, rotation=0)
            try:
                page.width, page.height, page.rotation = (
                    native.width,
                    native.height,
                    native.rotation,
                )
                unit = float(native.page_obj.attrs.get("UserUnit", 1))
                if not math.isfinite(unit) or unit <= 0:
                    raise ValueError("Invalid UserUnit")
                origin = native.bbox[:2]
                _, _, page.width, page.height = native_box(native.bbox, origin, unit)
                if page.width <= 0 or page.height <= 0 or page.rotation % 90:
                    raise ValueError("Invalid page dimensions or rotation")
                media, crop = native.page_obj.mediabox, native.page_obj.cropbox
                if crop != media:
                    page.crop_bbox = crop_in_native_frame(media, crop, page.rotation, unit)
                font_manager.register_page(native)
                hidden_glyphs = load_layout(native)
                if hidden_glyphs:
                    page.issues.append(
                        Issue(
                            code="NON_PAINTING_TEXT_PRESENT",
                            message=f"{hidden_glyphs} non-painting glyphs retained. They may belong to an OCR layer.",
                            page_index=page.index,
                        )
                    )
                words = native.extract_words(return_chars=True)
                for index, word in enumerate(words):
                    word["index"] = index
                xbase, ybase = native.bbox[:2]
                for index, word in enumerate(words):
                    bbox = native_box(
                        (word["x0"], word["top"], word["x1"], word["bottom"]), origin, unit
                    )
                    visibility = None
                    if page.crop_bbox is not None:
                        visible = intersection(bbox, page.crop_bbox)
                        visibility = (
                            "outside"
                            if visible is None
                            else "inside"
                            if visible == bbox
                            else "clipped"
                        )
                    page.words.append(
                        Word(
                            index=index,
                            text=word["text"],
                            font_name=word["chars"][0].get("fontname") if word["chars"] else None,
                            font_size=float(word["chars"][0]["size"]) * unit
                            if word["chars"]
                            else None,
                            bbox=bbox,
                            crop_visibility=visibility,
                        )
                    )
                lines: list[list[Word]] = []
                for word in sorted(page.words, key=lambda w: (w.bbox[1], w.bbox[0])):
                    if lines and abs(lines[-1][0].bbox[1] - word.bbox[1]) <= 3 * unit:
                        lines[-1].append(word)
                    else:
                        lines.append([word])
                numeric_evidence = numeric_context(native.chars)
                page.horizontal_rules = horizontal_rules(native, unit, (xbase, ybase), page.width)
                letter_evidence = letter_context(
                    native.chars, embedded_font_widths(native, font_metric_cache)
                )
                lines = [part for line in lines for part in split_line_words(line)]
                for ordinal, line in enumerate(lines):
                    line.sort(key=lambda w: w.bbox[0])
                    normalized, edits = reconstruct_numeric_line(
                        [words[w.index] for w in line],
                        native.chars,
                        native.edges,
                        context=numeric_evidence,
                    )
                    edits.extend(
                        letter_joins(
                            [words[w.index] for w in line],
                            native.chars,
                            letter_evidence,
                            native.edges,
                        )
                    )
                    if edits:
                        normalized = apply_word_joins(line, edits)
                    page.blocks.append(
                        TextBlock(
                            id=f"{digest}:p{number - 1}:line{ordinal}",
                            raw_text=" ".join(w.text for w in line),
                            normalized_text=normalized if edits else None,
                            normalizations=edits,
                            bbox=(
                                min(w.bbox[0] for w in line),
                                min(w.bbox[1] for w in line),
                                max(w.bbox[2] for w in line),
                                max(w.bbox[3] for w in line),
                            ),
                            source_word_indices=[w.index for w in line],
                        )
                    )
                if self.config.tables != "off":
                    try:
                        candidates = native.find_tables()
                        ruled_count = len(candidates)
                        candidates = [*candidates, *partial_rule_grids(native.edges, words)]
                        physical_count = len(candidates)
                        if self.config.tables == "auto":
                            candidates.extend(borderless_grids(words))
                        if len(candidates) > 50:
                            raise ValueError("Too many table candidates")
                        claimed = set()
                        for ordinal, candidate in enumerate(candidates):
                            try:
                                table = reconstruct_table(
                                    candidate,
                                    page,
                                    words,
                                    native.chars,
                                    native.edges,
                                    numeric_evidence,
                                    unit,
                                    (xbase, ybase),
                                    f"{digest}:p{number - 1}:table{ordinal}",
                                )
                                if table is not None:
                                    if ordinal >= physical_count:
                                        table.method = "geometric_borderless"
                                    if self.config.table_headers == "conservative":
                                        try:
                                            table = infer_headers(table, words)
                                        except ValueError:
                                            page.issues.append(
                                                Issue(
                                                    code="TABLE_HEADERS_UNRESOLVED",
                                                    message="Header inference was inconsistent; grid and raw text retained.",
                                                    page_index=page.index,
                                                )
                                            )
                                    if claimed.intersection(table.source_word_indices):
                                        if ordinal >= ruled_count:
                                            continue
                                        raise ValueError("Overlapping table candidates")
                                    page.tables.append(table)
                                    claimed.update(table.source_word_indices)
                            except ValueError:
                                if ordinal >= physical_count:
                                    continue
                                page.issues.append(
                                    Issue(
                                        code="TABLE_STRUCTURE_UNRESOLVED",
                                        message="A ruled-table candidate could not be reconstructed safely; raw text retained.",
                                        page_index=page.index,
                                    )
                                )
                    except Exception as error:
                        logger.debug(
                            "Table extraction failed on page %d (%s)",
                            number,
                            type(error).__name__,
                        )
                        page.issues.append(
                            Issue(
                                code="TABLE_DETECTION_FAILED",
                                message="Ruled-table detection failed; native text retained.",
                                page_index=page.index,
                            )
                        )
                if native.images:
                    page.issues.append(
                        Issue(
                            code="IMAGE_CONTENT_NOT_PARSED",
                            message="Image content was not OCRed or exported; text may be missing.",
                            page_index=page.index,
                        )
                    )
                if any("(cid:" in word.text for word in page.words):
                    page.issues.append(
                        Issue(
                            code="UNMAPPED_GLYPH",
                            message="Some PDF glyphs lack Unicode mappings; native text needs OCR review.",
                            page_index=page.index,
                        )
                    )
                if not words and (native.curves or native.lines or native.rects):
                    page.issues.append(
                        Issue(
                            code="NON_TEXT_CONTENT",
                            message="Graphics or outlined text require processing not yet supported.",
                            page_index=page.index,
                        )
                    )
                if page.crop_bbox is not None:
                    page.issues.append(
                        Issue(
                            code="CROPBOX_NOT_APPLIED",
                            message="MediaBox text retained. Inspect the CropBox and word visibility before indexing.",
                            page_index=page.index,
                        )
                    )
                reconstruct_layout(page)
            except Exception as error:
                logger.debug(
                    "Native extraction failed on page %d (%s)", number, type(error).__name__
                )
                page.issues.append(
                    Issue(
                        code="PAGE_EXTRACTION_FAILED",
                        message="Native extraction failed on this page.",
                        page_index=page.index,
                    )
                )
            finally:
                native.close()
            page.status = page_status(page)
            yield page

    def iter_pages(self, source, *, page_numbers=None):
        content = read_pdf(source, self.config.max_file_bytes)
        digest = hashlib.sha256(content).hexdigest()
        with self._document_pages(content, digest, page_numbers) as (count, _, _, pages):
            for page in pages:
                if self.config.errors == "strict" and page.status != "complete":
                    result = ParseResult(
                        Document(
                            source_sha256=digest,
                            page_count=count,
                            selected_page_numbers=[page.index + 1],
                            status=page.status,
                            extraction_scope=(
                                "native_text_only"
                                if self.config.tables == "off"
                                else "native_text_and_tables"
                                if self.config.tables == "auto"
                                else "native_text_and_ruled_tables"
                            ),
                            reading_order="layout_regions_heuristic",
                            manifest={
                                "engine": version("trueparse"),
                                "config": self.config.model_dump_json(),
                            },
                            pages=[page],
                        )
                    )
                    result._check_policy(self.config)
                yield page

    def parse(
        self, source: str | Path | bytes, *, page_numbers: list[int] | None = None
    ) -> ParseResult:
        content = read_pdf(source, self.config.max_file_bytes)
        digest = hashlib.sha256(content).hexdigest()
        with self._document_pages(content, digest, page_numbers) as (
            count,
            selected,
            font_manager,
            stream,
        ):
            pages = list(stream)
        status = document_status(pages)
        mark_repeated_margins(pages)
        link_continued_tables(pages)
        result = ParseResult(
            Document(
                source_sha256=digest,
                page_count=count,
                selected_page_numbers=sorted(selected),
                status=status,
                extraction_scope="native_text_and_ruled_tables"
                if self.config.tables == "ruled"
                else "native_text_and_tables"
                if self.config.tables == "auto"
                else "native_text_only",
                pages=pages,
                reading_order="layout_regions_heuristic",
                manifest={
                    "engine": version("trueparse"),
                    "pdfplumber": version("pdfplumber"),
                    "config": self.config.model_dump_json(),
                    "numeric_reconstruction": "zero-width-digit-v2",
                    "font_decoding": "embedded-identical-glyph-v1",
                    "font_recoveries": json.dumps(list(font_manager.recoveries.values())),
                },
            )
        )
        return result._check_policy(self.config)
