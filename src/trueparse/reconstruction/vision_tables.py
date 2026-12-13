"""Conservative conversion of model HTML tables to the common table IR.

HTML is never executed or emitted as a standalone output format. Malformed,
nested, oversized or ragged grids are rejected; the caller retains the original
model response as evidence, which may appear as a string in JSON exports.
"""

import re
import unicodedata
from collections import defaultdict, deque
from html.parser import HTMLParser

from ..ir import Table, TableCell


def reconstruct_region_table(region, page):
    table = reconstruct_vision_table(region.raw_response, region_id=region.id, bbox=region.bbox)
    indices = set(region.source_word_indices)
    return bind_native_words(
        table,
        [word for word in page.words if word.index in indices],
        [edit for block in page.blocks for edit in block.normalizations],
    )


def bind_native_words(table, words, edits=()):
    """Adopt model topology only when its cell tokens account for every native word.

    Repeated values are matched in source geometric order. Cell coordinates come
    from those matched words, never an assumed equally spaced grid.
    """
    if not words:
        return table

    def tokens(text):
        text = unicodedata.normalize("NFKC", text).translate(
            str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"'})
        )
        return re.findall(r"[^\W\d_]+|\d+|[^\w\s]|_", text)

    available = defaultdict(deque)
    pairs = {
        pair
        for edit in edits
        for pair in zip(edit.source_word_indices, edit.source_word_indices[1:])
    }
    groups = []
    for word in sorted(words, key=lambda w: (w.bbox[1], w.bbox[0])):
        if groups and (groups[-1][-1].index, word.index) in pairs:
            groups[-1].append(word)
        else:
            groups.append([word])
    group_tokens = [tokens("".join(word.text for word in group)) for group in groups]
    for group_index, parts in enumerate(group_tokens):
        if not parts:
            raise ValueError("Native word has no matchable text")
        available[parts[0]].append(group_index)
    assignments = []
    for cell in table.cells:
        assigned_groups = []
        parts = tokens(cell.display_text)
        position = 0
        while position < len(parts):
            candidates = available[parts[position]]
            match = next(
                (
                    index
                    for index in candidates
                    if parts[position : position + len(group_tokens[index])] == group_tokens[index]
                ),
                None,
            )
            if match is None:
                raise ValueError("Model table text differs from native evidence")
            candidates.remove(match)
            assigned_groups.append(match)
            position += len(group_tokens[match])
        assignments.append(
            [word for group_index in assigned_groups for word in groups[group_index]]
        )
    if any(available.values()):
        raise ValueError("Model table omits native words")
    value = table.model_dump()
    for cell, assigned in zip(value["cells"], assignments):
        cell["source_word_indices"] = [word.index for word in assigned]
        if assigned:
            cell["bbox"] = (
                min(w.bbox[0] for w in assigned),
                min(w.bbox[1] for w in assigned),
                max(w.bbox[2] for w in assigned),
                max(w.bbox[3] for w in assigned),
            )
    value["source_word_indices"] = [word.index for assigned in assignments for word in assigned]
    grid = {}
    for cell in value["cells"]:
        for row in range(cell["row"], cell["row"] + cell["row_span"]):
            for column in range(cell["column"], cell["column"] + cell["col_span"]):
                grid[row, column] = cell
    for axis, outer, inner in (
        (0, table.row_count, table.column_count),
        (1, table.column_count, table.row_count),
    ):
        for fixed in range(outer):
            previous = None
            for moving in range(inner):
                cell = grid[fixed, moving] if axis == 0 else grid[moving, fixed]
                if cell["bbox"] is None or (previous and cell["id"] == previous["id"]):
                    continue
                if previous and previous["bbox"][axis + 2] > cell["bbox"][axis] + 2:
                    raise ValueError("Model cell assignments contradict native geometry")
                previous = cell
    return Table.model_validate(value)


class _TableParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows = []
        self.row = None
        self.cell = None
        self.inside = False
        self.tables = 0

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            if self.inside or self.tables:
                raise ValueError("Expected exactly one non-nested table")
            self.inside = True
            self.tables += 1
        elif tag == "tr" and self.inside:
            if self.row is not None or len(self.rows) >= 500:
                raise ValueError("Invalid or oversized row structure")
            self.row = []
        elif tag in {"td", "th"} and self.inside:
            if self.row is None or self.cell is not None or len(self.row) >= 100:
                raise ValueError("Invalid cell structure")
            attrs = dict(attrs)
            rowspan, colspan = int(attrs.get("rowspan", "1")), int(attrs.get("colspan", "1"))
            if not 1 <= rowspan <= 500 or not 1 <= colspan <= 100:
                raise ValueError("Invalid cell span")
            self.cell = {"row_span": rowspan, "col_span": colspan, "text": [], "tag": tag}
        elif tag == "br" and self.cell is not None:
            self.cell["text"].append("\n")
        elif self.inside and tag not in {
            "thead",
            "tbody",
            "tfoot",
            "b",
            "i",
            "em",
            "strong",
            "span",
        }:
            raise ValueError("Unsupported table markup")

    def handle_endtag(self, tag):
        if tag in {"td", "th"} and self.inside:
            if self.cell is None or self.cell["tag"] != tag:
                raise ValueError("Unbalanced cell markup")
            self.row.append(self.cell)
            self.cell = None
        elif tag == "tr" and self.inside:
            if self.row is None or self.cell is not None:
                raise ValueError("Unbalanced row markup")
            self.rows.append(self.row)
            self.row = None
        elif tag == "table":
            if not self.inside or self.row is not None:
                raise ValueError("Unbalanced table markup")
            self.inside = False

    def handle_data(self, data):
        if self.cell is not None:
            self.cell["text"].append(data)
        elif self.inside and data.strip():
            raise ValueError("Text outside table cells")


def reconstruct_vision_table(response, *, region_id, bbox):
    """Return validated topology without inventing cell coordinates or native ownership."""
    if len(response) > 1_000_000:
        raise ValueError("Table response exceeds size budget")
    parser = _TableParser()
    parser.feed(response)
    parser.close()
    if parser.tables != 1 or parser.inside or not parser.rows:
        raise ValueError("Missing or incomplete table")
    occupied, cells = set(), []
    for row_index, row in enumerate(parser.rows):
        column = 0
        for raw in row:
            while (row_index, column) in occupied:
                column += 1
            rowspan, colspan = raw["row_span"], raw["col_span"]
            if row_index + rowspan > len(parser.rows) or column + colspan > 100:
                raise ValueError("Cell extends outside grid budget")
            slots = {
                (r, c)
                for r in range(row_index, row_index + rowspan)
                for c in range(column, column + colspan)
            }
            if slots & occupied or len(occupied) + len(slots) > 10000:
                raise ValueError("Overlapping or oversized table grid")
            occupied.update(slots)
            cells.append(
                TableCell(
                    id=f"{region_id}:r{row_index}c{column}",
                    row=row_index,
                    column=column,
                    row_span=rowspan,
                    col_span=colspan,
                    bbox=None,
                    raw_text="".join(raw["text"]).strip(),
                    source_word_indices=[],
                )
            )
            column += colspan
    if not occupied:
        raise ValueError("Empty table")
    return Table(
        id=f"{region_id}:table",
        bbox=bbox,
        row_count=len(parser.rows),
        column_count=max(c for _, c in occupied) + 1,
        cells=cells,
        source_word_indices=[],
        method="vision_table",
        source_region_id=region_id,
    )
