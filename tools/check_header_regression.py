"""Verify reviewed financial header relationships while preserving extraction evidence."""

import json

from verification_support import regression_paths

from trueparse import ExportSpec, ParseConfig, Parser


def main():
    args = regression_paths("header")
    source = args.input / "annual-report-2025-2026.pdf"
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    before = Parser(ParseConfig(table_headers="off")).parse(source, page_numbers=[181])
    after = Parser().parse(source, page_numbers=[181])
    old_page, new_page = before.document.pages[0], after.document.pages[0]
    assert [w.model_dump() for w in new_page.words] == [w.model_dump() for w in old_page.words]
    assert [b.model_dump() for b in new_page.blocks] == [b.model_dump() for b in old_page.blocks]
    assert len(new_page.tables) == 2
    checked = []
    for table, old_table in zip(new_page.tables, old_page.tables):
        assert [(c.raw_text, c.normalized_text, c.row_span, c.col_span) for c in table.cells] == [
            (c.raw_text, c.normalized_text, c.row_span, c.col_span) for c in old_table.cells
        ]
        assert table.header_status == "heuristic" and table.header_rows == [0]
        by_id = {cell.id: cell for cell in table.cells}
        for amount, year, label in (
            ("132", "2026", "Government bonds"),
            ("186", "2025", "Government bonds"),
            ("4,692", "2026", "Mutual fund units"),
            ("2,903", "2025", "Mutual fund units"),
        ):
            cell = next((cell for cell in table.cells if cell.display_text == amount), None)
            if cell is None:
                continue
            columns = [by_id[id].display_text for id in cell.column_header_ids]
            rows = [by_id[id].display_text for id in cell.row_header_ids]
            assert len(columns) == 1 and year in columns[0]
            assert len(rows) == 1 and label in rows[0]
            checked.append({"amount": amount, "column_headers": columns, "row_headers": rows})
    assert len(checked) == 4
    for view in ("layout", "structured", "text"):
        after.export(ExportSpec(view=view), output / f"document-{view}.json")
    after.export(ExportSpec(format="markdown"), output / "document.md")
    summary = {
        "source": source.name,
        "page_number": 181,
        "scope": "One reviewed financial page; synthetic tests cover other header shapes",
        "raw_evidence_and_cell_text_unchanged": True,
        "verified_relationships": checked,
        "headers_remain_heuristic": True,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
