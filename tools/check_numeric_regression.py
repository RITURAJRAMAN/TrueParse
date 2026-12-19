"""Compare reviewed real pages against the untouched native-text baseline."""

import json

from verification_support import regression_paths

from trueparse import ExportSpec, Parser


def main():
    args = regression_paths("numeric")
    baseline = args.baseline
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    inventory = json.loads((baseline / "summary.json").read_text(encoding="utf-8-sig"))
    reviewed = [181, 56, 54, 7, 143]
    assert len(inventory["documents"]) == len(reviewed), "Expected the five reviewed PDFs"
    reports = []
    for item, number in zip(inventory["documents"], reviewed):
        old = json.loads(
            (baseline / item["output_directory"] / "document.json").read_text(encoding="utf-8")
        )
        result = Parser().parse(args.input / item["name"], page_numbers=[number])
        page = result.document.pages[0]
        original = old["pages"][number - 1]
        assert result.document.source_sha256 == item["source_sha256"]
        assert [b.raw_text for b in page.blocks] == [b["raw_text"] for b in original["blocks"]]
        assert [w.model_dump(mode="json", exclude={"crop_visibility"}) for w in page.words] == [
            {key: value for key, value in word.items() if key != "crop_visibility"}
            for word in original["words"]
        ]
        changes = [
            {
                "raw": block.raw_text,
                "normalized": block.normalized_text,
                "evidence": [edit.model_dump() for edit in block.normalizations],
            }
            for block in page.blocks
            if block.normalizations
        ]
        if number == 181:
            # The layout pass splits adjacent financial columns into separate blocks.
            corrections = {(c["raw"], c["normalized"]) for c in changes}
            assert {("27 5", "275"), ("33,7 7 0", "33,770")} <= corrections
            pairs = set()
            for table in page.tables:
                cells = {(c.row, c.column): (c.raw_text, c.display_text) for c in table.cells}
                for (row, col), left in cells.items():
                    if (row, col + 1) in cells:
                        pairs.add((left, cells[row, col + 1]))
            assert (("218", "218"), ("27 5", "275")) in pairs
            assert (("33,7 7 0", "33,770"), ("30,689", "30,689")) in pairs
        result.export(ExportSpec(), output / f"{item['output_directory']}-page-{number}.json")
        result.export(
            ExportSpec(format="markdown"), output / f"{item['output_directory']}-page-{number}.md"
        )
        reports.append(
            {
                "source": item["name"],
                "page_number": number,
                "raw_words_and_lines_unchanged": True,
                "changes": changes,
            }
        )
        print(json.dumps(reports[-1]), flush=True)
    (output / "summary.json").write_text(
        json.dumps(
            {
                "scope": "Five reviewed pages; not a whole-corpus accuracy benchmark",
                "documents": reports,
                "remaining": [
                    "Currency glyph H remains unresolved",
                    "This numeric regression does not validate table reconstruction; see the table/header checks",
                    "General word fragmentation and reading order are not addressed",
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
