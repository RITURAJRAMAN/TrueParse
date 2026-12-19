"""Severity policy for existing issue codes, including persisted documents."""

from enum import Enum


class IssueSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


def issue_severity(code: str) -> IssueSeverity:
    if code == "FALLBACK_SELECTED":
        return IssueSeverity.INFO
    if code == "TABLE_HEADERS_UNRESOLVED":
        return IssueSeverity.WARNING
    if code == "PAGE_EXTRACTION_FAILED":
        return IssueSeverity.CRITICAL
    # Includes unknown codes, unclassified images and uncertified model coverage.
    return IssueSeverity.ERROR
