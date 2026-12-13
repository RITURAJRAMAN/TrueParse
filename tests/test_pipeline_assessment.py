import json

from tools.assess_pipeline_outputs import assess, cell_value


def test_body_phrase_cannot_satisfy_a_heading_check(tmp_path):
    (tmp_path / "report.json").write_text(json.dumps({"identity": {"source_sha256": "a"}}))
    page = tmp_path / "page-001"
    page.mkdir()
    (page / "document.json").write_text('{"tables": []}')
    (page / "document.md").write_text("Body mentions Talent Development.\n\n## Talent Dev elopment")
    result = assess(
        tmp_path,
        {
            "source_sha256": "a",
            "scope": "test",
            "pages": {"1": {"headings": ["Talent Development"]}},
        },
    )
    assert result["passed"] == 0


def test_cell_lookup_requires_row_and_column_not_just_value_presence():
    def cell(row, column, text):
        return {"row": row, "column": column, "row_span": 1, "col_span": 1, "text": text}

    table = {
        "cells": [
            cell(0, 0, "Metric"),
            cell(0, 1, "FY 2026"),
            cell(0, 2, "FY 2025"),
            cell(1, 0, "Revenue"),
            cell(1, 1, "255,324"),
            cell(1, 2, "267,021"),
        ]
    }
    assert cell_value(table, "Revenue", "FY 2026") == "255,324"
    assert cell_value(table, "Revenue", "FY 2026") != "267,021"


def test_missing_envelope_page_is_a_failed_check_not_a_crash(tmp_path, pdf_bytes):
    from trueparse import ExportSpec, Parser

    with Parser() as parser:
        result = parser.parse(pdf_bytes, page_numbers=[1])
    result.export(ExportSpec(view="layout"), tmp_path / "document-layout.json")
    report = assess(
        tmp_path,
        {
            "source_sha256": result.document.source_sha256,
            "scope": "test",
            "pages": {"2": {"phrases": ["Second page"]}},
        },
    )
    assert report["passed"] == 0
    assert report["checks"][0]["actual"] == "missing"
