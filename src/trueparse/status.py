"""Aggregate extraction outcomes without changing the public status vocabulary."""

from .exceptions import InputError
from .ir import Document, Issue, Page
from .issues import IssueSeverity


def page_status(page: Page, *, visual_recovery: bool = False) -> str:
    """Keep explicit backend failures and account for partial visual recovery."""
    critical = page.status == "failed"
    partial = page.status == "partial"
    for issue in page.issues:
        severity = issue.severity
        critical |= severity == IssueSeverity.CRITICAL
        partial |= severity == IssueSeverity.ERROR
    if critical:
        if visual_recovery and (page.tables or any(e.selected for e in page.visual_elements)):
            return "partial"
        return "failed"
    return "partial" if partial else "complete"


def document_status(pages, issues=(), *, visual_recovery=False):
    """Finalize newly extracted pages before a backend publishes its document."""
    for page in pages:
        page.status = page_status(page, visual_recovery=visual_recovery)
    if all(page.status == "failed" for page in pages) or any(
        issue.severity == IssueSeverity.CRITICAL for issue in issues
    ):
        return "failed"
    if any(page.status != "complete" for page in pages) or any(
        issue.severity == IssueSeverity.ERROR for issue in issues
    ):
        return "partial"
    return "complete"


def account_for_selection(document: Document, page_numbers: list[int] | None) -> None:
    """Keep omissions visible even if a backend dropped a requested page."""
    requested = (
        sorted(page_numbers)
        if page_numbers is not None
        else list(range(1, document.page_count + 1))
    )
    if document.selected_page_numbers != requested:
        raise InputError("Backend returned a different page selection.")
    emitted = {page.index + 1 for page in document.pages}
    if len(emitted) != len(document.pages) or not emitted.issubset(requested):
        raise InputError("Backend returned duplicate or unrequested pages.")
    missing = [number for number in requested if number not in emitted]
    if missing:
        document.issues.extend(
            Issue(
                code="PAGE_NOT_RETURNED",
                message="The backend returned no record for this requested page.",
                page_index=number - 1,
            )
            for number in missing
        )
        if all(page.status == "failed" for page in document.pages):
            document.status = "failed"
        elif document.status == "complete":
            document.status = "partial"
