"""Shared PDF admission and page selection."""

from pathlib import Path

from .exceptions import (
    EncryptedDocumentError,
    InvalidDocumentError,
    InvalidPageSelectionError,
    ResourceLimitError,
)


def validate_pdf(content: bytes, limit: int) -> None:
    if not isinstance(content, bytes):
        raise InvalidDocumentError("Input must be PDF bytes.")
    if len(content) > limit:
        raise ResourceLimitError("File exceeds max_file_bytes.")
    if not content.startswith(b"%PDF-"):
        raise InvalidDocumentError("Input must start with a PDF header.")


def read_pdf(source: str | Path | bytes, limit: int) -> bytes:
    if isinstance(source, bytes):
        content = source
    else:
        with Path(source).open("rb") as stream:
            content = stream.read(limit + 1)
    validate_pdf(content, limit)
    return content


def validate_selection(pages: list[int] | None) -> None:
    if pages is None:
        return
    if not pages or any(type(n) is not int or n < 1 for n in pages):
        raise InvalidPageSelectionError(
            "page_numbers must contain positive one-based page numbers."
        )
    if len(set(pages)) != len(pages):
        raise InvalidPageSelectionError("page_numbers cannot contain duplicates.")


def select_pages(count: int, limit: int, pages: list[int] | None) -> list[int]:
    if count > limit:
        raise ResourceLimitError("Document exceeds max_pages.")
    if count < 1:
        raise InvalidDocumentError("PDF has no pages.")
    validate_selection(pages)
    if pages is None:
        return list(range(1, count + 1))
    if max(pages) > count:
        raise InvalidPageSelectionError("A requested page exceeds the PDF page count.")
    return sorted(pages)


def open_pdfium(content: bytes):
    import pypdfium2 as pdfium
    import pypdfium2.raw as raw

    try:
        return pdfium.PdfDocument(content)
    except pdfium.PdfiumError as error:
        if getattr(error, "err_code", None) == raw.FPDF_ERR_PASSWORD:
            raise EncryptedDocumentError("The PDF requires a password.") from error
        raise InvalidDocumentError("Cannot open PDF for document pipeline.") from error
