import io
import json

import pytest
from reportlab.pdfgen.canvas import Canvas

from trueparse import ExportSpec, IssueSeverity, ParseConfig, Parser, ParseResult
from trueparse.backends.native import NativeBackend
from trueparse.exceptions import InputError, PartialResultError
from trueparse.ir import Document, Issue, Page
from trueparse.status import account_for_selection, document_status


def page(index, *codes):
    return Page(
        index=index,
        width=100,
        height=100,
        rotation=0,
        issues=[Issue(code=code, message="test", page_index=index) for code in codes],
    )


@pytest.mark.parametrize(
    "code,severity,status",
    [
        ("FALLBACK_SELECTED", "info", "complete"),
        ("TABLE_HEADERS_UNRESOLVED", "warning", "complete"),
        ("IMAGE_CONTENT_NOT_PARSED", "error", "partial"),
        ("MODEL_COVERAGE_UNVERIFIED", "error", "partial"),
        ("UNMAPPED_GLYPH", "error", "partial"),
        ("TABLE_DETECTION_FAILED", "error", "partial"),
        ("UNKNOWN_FUTURE_ISSUE", "error", "partial"),
        ("PAGE_EXTRACTION_FAILED", "critical", "failed"),
    ],
)
def test_issue_policy(code, severity, status):
    item = page(0, code)
    assert item.issues[0].severity == IssueSeverity(severity)
    assert document_status([item]) == item.status == status


def test_document_and_page_outcomes():
    first = page(0, "TABLE_HEADERS_UNRESOLVED", "FALLBACK_SELECTED")
    second = page(1, "PAGE_EXTRACTION_FAILED", "UNMAPPED_GLYPH")
    assert document_status([first, second]) == "partial"
    assert (first.status, second.status) == ("complete", "failed")
    assert document_status([second]) == "failed"
    assert document_status([]) == "failed"
    assert (
        document_status([first], [Issue(code="UPSTREAM_PIPELINE_ERROR", message="x")]) == "partial"
    )
    assert first.status == "complete"
    first.status = "partial"
    assert document_status([first]) == "partial"


@pytest.mark.parametrize("view", ["layout", "structured", "text"])
def test_json_views_include_severity(view, pdf_bytes):
    with Parser() as parser:
        result = parser.parse(pdf_bytes)
    result.document.issues.append(Issue(code="FALLBACK_SELECTED", message="fallback"))
    result.document.pages[0].issues.append(
        Issue(code="TABLE_HEADERS_UNRESOLVED", message="header", page_index=0)
    )
    output = json.loads(result.render(ExportSpec(view=view)))
    assert output["schema_version"] == "0.4.0"
    assert output["issues"][0]["severity"] == "info"
    assert output["pages"][0]["issues"][0]["severity"] == "warning"
    assert result.statistics.issue_counts[IssueSeverity.INFO] == 1
    assert result.statistics.issue_counts[IssueSeverity.WARNING] == 1


def test_blank_and_selected_page_coverage():
    buf = io.BytesIO()
    canvas = Canvas(buf, invariant=1)
    canvas.drawString(35, 300, "Ignore this page")
    canvas.showPage()
    canvas.showPage()
    canvas.save()
    with Parser(ParseConfig(errors="strict", tables="off")) as parser:
        result = parser.parse(buf.getvalue(), page_numbers=[2])
    assert result.status == "complete"
    assert result.coverage.scope == "native_text_only"
    assert result.coverage.requested_pages == result.coverage.complete_pages == [2]
    assert not result.issues
    assert result.provenance.manifest["mode"] == "native"
    assert result.statistics.parse_seconds >= 0
    restored = ParseResult(Document.model_validate_json(result.render()))
    assert restored.statistics.parse_seconds is None
    assert restored.coverage == result.coverage
    assert restored.render() == result.render()


def test_unexpected_page_records_are_rejected(pdf_bytes):
    with Parser() as parser:
        doc = parser.parse(pdf_bytes, page_numbers=[1]).document
    with pytest.raises(InputError, match="selection"):
        account_for_selection(doc, [2])
    doc.pages.append(page(1))
    with pytest.raises(InputError, match="unrequested"):
        account_for_selection(doc, [1])
    doc.pages[1].index = 0
    with pytest.raises(InputError, match="duplicate"):
        account_for_selection(doc, [1])


@pytest.mark.parametrize("remaining,expected", [(0, "failed"), (1, "partial")])
def test_strict_detects_missing_page_records(monkeypatch, pdf_bytes, remaining, expected):
    original = NativeBackend.parse

    def drop(self, source, **kwargs):
        result = original(self, source, **kwargs)
        del result.document.pages[remaining:]
        return result

    monkeypatch.setattr(NativeBackend, "parse", drop)
    with Parser(ParseConfig(errors="strict")) as parser, pytest.raises(PartialResultError) as exc:
        parser.parse(pdf_bytes)
    result = exc.value.result
    assert result.status == expected
    assert result.coverage.missing_pages == list(range(remaining + 1, 3))
    assert result.statistics.issue_counts[IssueSeverity.ERROR] == 2 - remaining
    assert (
        json.loads(result.render(ExportSpec(view="text")))["issues"][0]["code"]
        == "PAGE_NOT_RETURNED"
    )


@pytest.mark.parametrize("schema", ["0.1.0", "0.2.0", "0.3.0"])
def test_existing_issue_wire_shape_and_saved_status(schema, pdf_bytes):
    with Parser() as parser:
        data = json.loads(parser.parse(pdf_bytes).render())
    data["schema_version"] = schema
    data["status"] = data["pages"][0]["status"] = "partial"
    data["pages"][0]["issues"] = [
        {"code": "TABLE_HEADERS_UNRESOLVED", "message": "retained", "page_index": 0}
    ]
    restored = ParseResult(Document.model_validate(data))
    assert restored.status == "partial"
    assert restored.issues[0].severity == IssueSeverity.WARNING
    assert restored.statistics.issue_counts[IssueSeverity.WARNING] == 1
    data["schema_version"] = "0.4.0"
    data["pages"][0]["issues"][0]["severity"] = "warning"
    assert json.loads(restored.render()) == data
