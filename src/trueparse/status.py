"""Aggregate extraction outcomes without changing the public status vocabulary."""


def document_status(pages):
    if all(page.status == "failed" for page in pages):
        return "failed"
    if any(page.status != "complete" or page.issues for page in pages):
        return "partial"
    return "complete"
