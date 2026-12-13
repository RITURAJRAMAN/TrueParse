"""Native text, numeric repair and ruled tables with conservative header inference.

OCR is outside this backend's scope; geometric structure remains heuristic.
"""

import hashlib
import io
import json
import math
from contextlib import closing
from importlib.metadata import version
from pathlib import Path

from ..config import ParseConfig
from ..exceptions import InputError, PartialResultError
from ..ir import Document, Issue, Page, TextBlock, Word
from ..reconstruction.glyphs import (
    apply_word_joins,
    embedded_font_widths,
    letter_context,
    letter_joins,
)
from ..reconstruction.headers import infer_headers
from ..reconstruction.layout import horizontal_rules, reconstruct_layout, split_line_words
from ..reconstruction.numbers import numeric_context, reconstruct_numeric_line
from ..reconstruction.partial_rules import partial_rule_grids
from ..reconstruction.tables import reconstruct_table
from ..result import ParseResult
from ..status import document_status
from .font_decoding import EmbeddedFontManager


class NativeBackend:
    def __init__(self, config: ParseConfig | None = None):
        self.config = config or ParseConfig()

    def parse(
        self, source: str | Path | bytes, *, page_numbers: list[int] | None = None
    ) -> ParseResult:
        import pdfplumber

        if isinstance(source, bytes):
            content = source
        else:
            with Path(source).open("rb") as stream:
                content = stream.read(self.config.max_file_bytes + 1)
        if len(content) > self.config.max_file_bytes:
            raise InputError("File exceeds max_file_bytes.")
        if not content.startswith(b"%PDF-"):
            raise InputError("Input must start with a PDF header.")
        digest = hashlib.sha256(content).hexdigest()
        try:
            pdf = pdfplumber.open(io.BytesIO(content))
        except Exception as error:
            raise InputError("Cannot open PDF; it may be encrypted or malformed.") from error
        font_manager = EmbeddedFontManager()
        with pdf, closing(font_manager):
            pdf.rsrcmgr = font_manager
            try:
                count = len(pdf.pages)
            except Exception as error:
                raise InputError("Cannot read PDF page inventory.") from error
            if count > self.config.max_pages:
                raise InputError("Document exceeds max_pages.")
            selected = list(range(1, count + 1)) if page_numbers is None else page_numbers
            if not selected or any(type(n) is not int or not 1 <= n <= count for n in selected):
                raise InputError("page_numbers must contain valid one-based page numbers.")
            if len(set(selected)) != len(selected):
                raise InputError("page_numbers cannot contain duplicates.")
            pages = []
            font_metric_cache = {}
            for number in sorted(selected):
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
                    page.width *= unit
                    page.height *= unit
                    font_manager.register_page(native)
                    words = native.extract_words(return_chars=True)
                    for index, word in enumerate(words):
                        word["index"] = index
                    xbase, ybase = native.bbox[:2]
                    for index, word in enumerate(words):
                        page.words.append(
                            Word(
                                index=index,
                                text=word["text"],
                                font_name=word["chars"][0].get("fontname")
                                if word["chars"]
                                else None,
                                font_size=float(word["chars"][0]["size"]) * unit
                                if word["chars"]
                                else None,
                                bbox=(
                                    (word["x0"] - xbase) * unit,
                                    (word["top"] - ybase) * unit,
                                    (word["x1"] - xbase) * unit,
                                    (word["bottom"] - ybase) * unit,
                                ),
                            )
                        )
                    lines: list[list[Word]] = []
                    for word in sorted(page.words, key=lambda w: (w.bbox[1], w.bbox[0])):
                        if lines and abs(lines[-1][0].bbox[1] - word.bbox[1]) <= 3 * unit:
                            lines[-1].append(word)
                        else:
                            lines.append([word])
                    numeric_evidence = numeric_context(native.chars)
                    page.horizontal_rules = horizontal_rules(
                        native, unit, (xbase, ybase), page.width
                    )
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
                    if self.config.tables == "ruled":
                        try:
                            candidates = native.find_tables()
                            ruled_count = len(candidates)
                            candidates = [*candidates, *partial_rule_grids(native.edges, words)]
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
                                    page.issues.append(
                                        Issue(
                                            code="TABLE_STRUCTURE_UNRESOLVED",
                                            message="A ruled-table candidate could not be reconstructed safely; raw text retained.",
                                            page_index=page.index,
                                        )
                                    )
                        except Exception:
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
                    if native.cropbox and tuple(native.cropbox) != tuple(native.mediabox):
                        page.issues.append(
                            Issue(
                                code="CROPBOX_NOT_APPLIED",
                                message="This initial extractor uses MediaBox; inspect visibility before indexing.",
                                page_index=page.index,
                            )
                        )
                    if page.issues:
                        page.status = "partial"
                    reconstruct_layout(page)
                except Exception:
                    page.status = "failed"
                    page.issues.append(
                        Issue(
                            code="PAGE_EXTRACTION_FAILED",
                            message="Native extraction failed on this page.",
                            page_index=page.index,
                        )
                    )
                finally:
                    native.close()
                pages.append(page)
        status = document_status(pages)
        result = ParseResult(
            Document(
                source_sha256=digest,
                page_count=count,
                selected_page_numbers=sorted(selected),
                status=status,
                extraction_scope="native_text_and_ruled_tables"
                if self.config.tables == "ruled"
                else "native_text_only",
                pages=pages,
                reading_order="layout_regions_heuristic",
                manifest={
                    "engine": version("trueparse"),
                    "pdfplumber": version("pdfplumber"),
                    "config": self.config.model_dump_json(),
                    "numeric_reconstruction": "zero-width-digit-v1",
                    "font_decoding": "embedded-identical-glyph-v1",
                    "font_recoveries": json.dumps(list(font_manager.recoveries.values())),
                },
            )
        )
        if status != "complete" and self.config.errors == "strict":
            raise PartialResultError(result)
        return result
