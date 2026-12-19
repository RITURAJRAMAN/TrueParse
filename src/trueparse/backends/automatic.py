"""Native-first routing to locally prepared Docling OCR."""

import json
import re

from ..config import ExportSpec
from ..exceptions import BackendUnavailableError, TrueParseError
from ..ir import Issue
from ..result import ParseResult
from ..status import document_status

OCR_SIGNALS = {"IMAGE_CONTENT_NOT_PARSED", "NON_TEXT_CONTENT", "UNMAPPED_GLYPH"}
TEXT_TOKENS = re.compile(r"\([+−-]?[\d,.]+\)|[+−-]?[₹$€£¥]?\d+(?:[,.:/−-]\d+)*(?:[%‰])?|[^\W_]+")
UNMAPPED_GLYPH = re.compile(r"\(cid:\d+\)")


def needs_ocr(page):
    codes = {issue.code for issue in page.issues}
    if page.status == "failed" or "UNMAPPED_GLYPH" in codes:
        return True
    usable = sum(c.isalnum() for word in page.words for c in word.text)
    return usable < 24 and bool(codes & OCR_SIGNALS)


def has_text_recovery(native, recognized):
    """Replace a page only when no usable native text needs positional reconciliation."""
    if any(TEXT_TOKENS.search(UNMAPPED_GLYPH.sub("", word.text)) for word in native.words):
        return False
    return bool(TEXT_TOKENS.search(recognized))


class AutomaticBackend:
    def __init__(self, config, load_ocr):
        self.config = config
        self.load_ocr = load_ocr
        self.profiles = {}

    def parse(self, source, *, page_numbers=None):
        from .native import NativeBackend

        config = self.config.model_copy(update={"errors": "continue"})
        result = NativeBackend(config).parse(source, page_numbers=page_numbers)
        document = result.document
        candidates = {page.index for page in document.pages if needs_ocr(page)}
        if not candidates:
            return result

        eligible = set(sorted(candidates)[: config.auto_ocr_max_pages])
        ocr = None
        if eligible:
            try:
                ocr, profiles = self.load_ocr(config)
                self.profiles.update(profiles)
            except BackendUnavailableError:
                pass

        entries, pages = [], []
        selected_ocr = False
        for page in document.pages:
            number = page.index + 1
            native = document.model_copy(
                update={"selected_page_numbers": [number], "pages": [page], "status": page.status}
            )
            selected = native
            alternatives = []
            reason = "native"
            if page.index in candidates:
                reason = "page_budget" if page.index not in eligible else "ocr_unavailable"
                if page.index in eligible and ocr is not None:
                    try:
                        candidate = ocr.parse(source, page_numbers=[number])
                        recovered = candidate.document
                        output = json.loads(candidate.render(ExportSpec(view="text")))
                        recognized = output["pages"][0]["text"] if output["pages"] else ""
                        if (
                            recovered.source_sha256 == document.source_sha256
                            and recovered.page_count == document.page_count
                            and recovered.selected_page_numbers == [number]
                            and len(recovered.pages) == 1
                            and recovered.pages[0].index == page.index
                            and recovered.status != "failed"
                            and not recovered.issues
                            and has_text_recovery(page, recognized)
                        ):
                            reason, selected = "ocr_recovery", recovered
                            alternatives.append(native.model_dump(mode="json"))
                            selected_ocr = True
                        else:
                            reason = "recovery_unverified"
                            if recovered.source_sha256 == document.source_sha256:
                                alternatives.append(recovered.model_dump(mode="json"))
                    except (TrueParseError, OSError, ValueError, RuntimeError):
                        reason = "ocr_failed"
                if selected is native:
                    page.issues.append(
                        Issue(
                            code="AUTO_OCR_UNRESOLVED",
                            message=f"Native page retained. Automatic OCR outcome: {reason}.",
                            page_index=page.index,
                        )
                    )
            pages.extend(selected.pages)
            entries.append(
                {
                    "page_number": number,
                    "selected_document": selected,
                    "alternatives": alternatives,
                    "selection_evidence": {"reason": reason},
                }
            )
        document.status = document_status(pages, document.issues)
        if selected_ocr or any(entry["alternatives"] for entry in entries):
            for entry in entries:
                entry["selected_document"] = entry["selected_document"].model_dump(mode="json")
            document.provider_schema = "document_collection"
            document.provider_document = {"primary_mode": "auto", "pages": entries}
            document.extraction_scope = "model_assisted"
            document.pages = pages
        return ParseResult(document)
