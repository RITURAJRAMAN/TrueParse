"""Conservative, explicitly heuristic header relations for reconstructed grids."""

import re

from ..ir import HeaderInference, Table


def numeric_value(text):
    value = text.strip().replace("\u00a0", " ")
    return bool(
        re.fullmatch(
            r"(?:[-+]?[$€£₹]?\s*\d[\d,.]*(?:\s*%)?|\([$€£₹]?\s*\d[\d,.]*(?:\s*%)?\))", value
        )
    )


def infer_headers(table, native_words):
    """Infer a short bold header prefix only when contrasting numeric body cells exist."""
    words = {word["index"]: word for word in native_words}

    def fonts(cell):
        return [
            char.get("fontname", "")
            for index in cell.source_word_indices
            for char in words[index].get("chars", [])
            if not char["text"].isspace()
        ]

    def bold(cell):
        names = fonts(cell)
        return bool(names) and all("bold" in name.lower() for name in names)

    if not any(
        cell.column > 0 and numeric_value(cell.display_text) and not bold(cell)
        for cell in table.cells
        if cell.row > 0
    ):
        return table
    header_rows = []
    for row in range(min(3, table.row_count - 1)):
        cells = [
            cell
            for cell in table.cells
            if cell.row <= row < cell.row + cell.row_span and cell.display_text.strip()
        ]
        if len(cells) < 2 or any(cell.col_span == table.column_count for cell in cells):
            break
        if not all(bold(cell) for cell in cells):
            break
        first_column = next(
            (cell.display_text.strip().lower() for cell in cells if cell.column == 0), ""
        )
        year_labels_allowed = first_column in {
            "",
            "metric",
            "description",
            "item",
            "category",
            "account",
            "particulars",
            "period",
        }
        if any(
            numeric_value(cell.display_text)
            and not (
                year_labels_allowed and re.fullmatch(r"(?:19|20)\d{2}", cell.display_text.strip())
            )
            for cell in cells
        ):
            break
        header_rows.append(row)
    if not header_rows:
        return table
    header_cells = [cell for cell in table.cells if cell.row < len(header_rows)]
    if any(cell.row + cell.row_span > len(header_rows) for cell in header_cells):
        return table
    output = table.model_copy(deep=True)
    headers = [
        cell for cell in output.cells if cell.row < len(header_rows) and cell.display_text.strip()
    ]
    for cell in headers:
        cell.role = "column_header"
    for cell in output.cells:
        if not cell.display_text.strip():
            continue
        if cell.row >= len(header_rows):
            # Full-width section labels remain unclassified, not column/data headers.
            if cell.col_span == table.column_count:
                continue
            cell.role = "data"
        cell.column_header_ids = [
            header.id
            for header in headers
            if header.row + header.row_span <= cell.row
            and header.column < cell.column + cell.col_span
            and cell.column < header.column + header.col_span
        ]
    for label in output.cells:
        if label.row < len(header_rows) or label.column != 0 or label.col_span != 1:
            continue
        text = label.display_text.strip()
        if numeric_value(text) or not any(char.isalpha() for char in text):
            continue
        values = [
            cell
            for cell in output.cells
            if label.row <= cell.row < label.row + label.row_span
            and cell.column > 0
            and (numeric_value(cell.display_text) or cell.display_text.strip() in {"-", "–", "—"})
        ]
        if values:
            label.role = "row_header"
            for cell in values:
                cell.row_header_ids.append(label.id)
    output.header_rows = header_rows
    output.header_status = "heuristic"
    output.header_evidence = HeaderInference(
        source_word_indices=sorted(
            {index for cell in headers for index in cell.source_word_indices}
        ),
        font_names=sorted({name for cell in header_cells for name in fonts(cell)}),
        signals=[
            "bold_top_rows",
            "non_value_labels_or_years",
            "contrasting_numeric_body",
            "column_overlap",
            "row_labels_linked_only_to_numeric_or_dash_cells",
        ],
    )
    return Table.model_validate(output.model_dump())
