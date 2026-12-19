"""Native ruled-table topology, with conservative word ownership checks."""

from bisect import bisect_right

from ..ir import Table, TableCell
from .glyphs import apply_word_joins
from .numbers import reconstruct_numeric_line


def link_continued_tables(pages):
    def signature(table):
        if table.header_status != "heuristic" or table.header_rows != [0]:
            return None
        labels = [
            (cell.column, " ".join(cell.display_text.casefold().split()), cell.col_span)
            for cell in table.cells
            if cell.row == 0
        ]
        return (table.column_count, tuple(labels)) if all(label for _, label, _ in labels) else None

    for previous, current in zip(pages, pages[1:]):
        if current.index != previous.index + 1 or not previous.tables or not current.tables:
            continue
        tail = max(previous.tables, key=lambda table: table.bbox[3])
        head = min(current.tables, key=lambda table: table.bbox[1])
        expected = signature(tail)
        if (
            expected
            and signature(head) == expected
            and tail.bbox[3] >= previous.height * 0.75
            and head.bbox[1] <= current.height * 0.25
            and abs(tail.bbox[0] - head.bbox[0]) <= 6
            and abs(tail.bbox[2] - head.bbox[2]) <= 6
        ):
            head.continues_table_id = tail.id


def reconstruct_table(candidate, page, native_words, chars, edges, context, unit, origin, table_id):
    boxes = [tuple(round(v, 3) for v in box) for box in candidate.cells]
    xs = sorted({v for box in boxes for v in (box[0], box[2])})
    ys = sorted({v for box in boxes for v in (box[1], box[3])})
    rows, columns = len(ys) - 1, len(xs) - 1
    if rows < 2 or columns < 2:
        return None
    if rows > 500 or columns > 100 or rows * columns > 10000:
        raise ValueError("Grid budget exceeded")
    grid, cell_specs = {}, []
    x_indices = {value: index for index, value in enumerate(xs)}
    y_indices = {value: index for index, value in enumerate(ys)}
    for index, box in enumerate(boxes):
        col, row = x_indices[box[0]], y_indices[box[1]]
        colspan, rowspan = x_indices[box[2]] - col, y_indices[box[3]] - row
        for r in range(row, row + rowspan):
            for c in range(col, col + colspan):
                if (r, c) in grid:
                    raise ValueError("Overlapping cell topology")
                grid[r, c] = index
        cell_specs.append((box, row, col, rowspan, colspan))
    if len(grid) != rows * columns:
        raise ValueError("Missing grid slots")
    assigned = [[] for _ in boxes]
    owned = set()
    for word in native_words:
        x, y = (word["x0"] + word["x1"]) / 2, (word["top"] + word["bottom"]) / 2
        if xs[0] <= x < xs[-1] and ys[0] <= y < ys[-1]:
            cell_index = grid[bisect_right(ys, y) - 1, bisect_right(xs, x) - 1]
            box = boxes[cell_index]
            if word["x0"] < box[0] - 2 or word["x1"] > box[2] + 2:
                raise ValueError("A word crosses cell boundaries")
            assigned[cell_index].append(word)
            owned.add(word["index"])
    if len(owned) < 2:
        return None
    # Filled backgrounds/decorative rules can create many tiny, mostly empty cells.
    # Sparse legitimate grids also abstain until a stronger table strategy exists.
    if len(boxes) >= 12 and sum(bool(words) for words in assigned) / len(boxes) < 0.25:
        raise ValueError("Sparse grid is not reliable enough for ruled-table reconstruction")
    xbase, ybase = origin

    def canonical(box):
        return (
            (box[0] - xbase) * unit,
            (box[1] - ybase) * unit,
            (box[2] - xbase) * unit,
            (box[3] - ybase) * unit,
        )

    cells = []
    letter_edits = [
        edit
        for block in page.blocks
        for edit in block.normalizations
        if edit.kind == "zero_width_letter_join"
    ]
    source_words = {word.index: word for word in page.words}
    for index, (box, row, column, rowspan, colspan) in enumerate(cell_specs):
        lines = []
        for word in sorted(assigned[index], key=lambda w: (w["top"], w["x0"])):
            if lines and abs(lines[-1][0]["top"] - word["top"]) <= 3:
                lines[-1].append(word)
            else:
                lines.append([word])
        raw, normalized, edits = [], [], []
        for line in lines:
            line.sort(key=lambda w: w["x0"])
            text, changes = reconstruct_numeric_line(line, chars, edges, context=context)
            indices = {word["index"] for word in line}
            changes.extend(
                edit for edit in letter_edits if set(edit.source_word_indices) <= indices
            )
            if changes:
                text = apply_word_joins([source_words[word["index"]] for word in line], changes)
            raw.append(" ".join(word["text"] for word in line))
            normalized.append(text)
            edits.extend(changes)
        cells.append(
            TableCell(
                id=f"{table_id}:r{row}c{column}",
                row=row,
                column=column,
                row_span=rowspan,
                col_span=colspan,
                bbox=canonical(box),
                raw_text="\n".join(raw),
                normalized_text="\n".join(normalized) if edits else None,
                normalizations=edits,
                source_word_indices=[word["index"] for line in lines for word in line],
            )
        )
    return Table(
        id=table_id,
        bbox=canonical((xs[0], ys[0], xs[-1], ys[-1])),
        row_count=rows,
        column_count=columns,
        cells=sorted(cells, key=lambda c: (c.row, c.column)),
        source_word_indices=sorted(owned),
        source_block_ids=[
            block.id for block in page.blocks if set(block.source_word_indices) & owned
        ],
    )
