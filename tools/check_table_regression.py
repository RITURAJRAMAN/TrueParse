"""Check ruled-table behavior on five reviewed pages without changing the baseline."""

import json

from verification_support import regression_paths

from trueparse import ExportSpec, Parser


def main():
    args = regression_paths("table")
    baseline = args.baseline
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    inventory = json.loads((baseline / "summary.json").read_text(encoding="utf-8-sig"))
    rows = []
    for document, number in zip(inventory["documents"], [181, 56, 54, 7, 143]):
        result = Parser().parse(args.input / document["name"], page_numbers=[number])
        page = result.document.pages[0]
        original = json.loads(
            (baseline / document["output_directory"] / "document.json").read_text(encoding="utf-8")
        )
        assert [
            word.model_dump(mode="json", exclude={"crop_visibility"}) for word in page.words
        ] == [
            {key: value for key, value in word.items() if key != "crop_visibility"}
            for word in original["pages"][number - 1]["words"]
        ]
        assert [block.raw_text for block in page.blocks] == [
            block["raw_text"] for block in original["pages"][number - 1]["blocks"]
        ]
        assert result.document.source_sha256 == document["source_sha256"]
        if number == 181:
            assert len(page.tables) == 2
            cell_texts = [cell.display_text for table in page.tables for cell in table.cells]
            assert "275" in cell_texts and "33,770" in cell_texts
        if number == 7:
            assert not page.tables, "Do not promote the presentation's decorative grid to a table"
            assert any(i.code == "TABLE_STRUCTURE_UNRESOLVED" for i in page.issues)
        for view in ("layout", "structured", "text"):
            result.export(
                ExportSpec(view=view), output / f"{document['output_directory']}-{view}.json"
            )
        result.export(ExportSpec(format="markdown"), output / f"{document['output_directory']}.md")
        row = {
            "source": document["name"],
            "page_number": number,
            "raw_evidence_unchanged": True,
            "tables": [
                {
                    "rows": table.row_count,
                    "columns": table.column_count,
                    "cells": len(table.cells),
                    "spanning_cells": sum(c.row_span > 1 or c.col_span > 1 for c in table.cells),
                }
                for table in page.tables
            ],
            "issues": [issue.code for issue in page.issues],
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    (output / "summary.json").write_text(
        json.dumps(
            {"scope": "Five reviewed pages, ruled-table strategy only", "pages": rows}, indent=2
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
