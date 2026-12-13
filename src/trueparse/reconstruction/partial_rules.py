"""Recover grids whose row rules are drawn as separate column segments."""

from bisect import bisect_right
from dataclasses import dataclass
from statistics import median


@dataclass
class GridCandidate:
    cells: list


def partial_rule_grids(edges, words):
    """Require physical separators, a corroborating outer rule and occupied cells.

    No vocabulary, page positions or document identifiers enter the decision.
    Two columns of aligned prose alone are not evidence of a table.
    """
    if not words:
        return
    height = median(w["bottom"] - w["top"] for w in words)
    if height <= 0:
        return
    tolerance = min(2, height / 4)
    levels = []
    segments = sorted(
        (e["top"], e["x0"], e["x1"])
        for e in edges
        if e.get("orientation") == "h" and e["x1"] - e["x0"] >= 4 * height
    )
    for y, left, right in segments:
        if not levels or y - levels[-1][0] > tolerance:
            levels.append((y, []))
        levels[-1][1].append((left, right))
    consumed = set()
    for index, (middle, spans) in enumerate(levels):
        if middle in consumed:
            continue
        spans = sorted(set(spans))
        if not 2 <= len(spans) <= 100 or any(
            not 0 < b[0] - a[1] <= height for a, b in zip(spans, spans[1:])
        ):
            continue
        left, right = spans[0][0], spans[-1][1]
        cuts = [left, *((a[1] + b[0]) / 2 for a, b in zip(spans, spans[1:])), right]

        def matches(segment, span):
            return all(abs(a - b) <= height for a, b in zip(segment, span))

        def boundary(y, pieces):
            return any(matches(piece, span) for piece in pieces for span in spans)

        top = next((y for y, s in reversed(levels[:index]) if boundary(y, s)), None)
        if top is None:
            continue
        row_rules = [top, middle]
        for y, pieces in levels[index + 1 :]:
            if not boundary(y, pieces):
                continue
            row_rules.append(y)
            if not all(any(matches(piece, span) for piece in pieces) for span in spans):
                break
        if len(row_rules) < 3 or min(b - a for a, b in zip(row_rules, row_rules[1:])) < height:
            continue
        # The header must form a separate text band immediately above the first
        # rule, with a label in every column. Never absorb a preceding paragraph.
        header = [
            w
            for w in words
            if left <= w["x0"] and w["x1"] <= right and 0 <= top - w["bottom"] <= height
        ]
        if not header or max(w["top"] for w in header) - min(w["top"] for w in header) > tolerance:
            continue
        bounds = [min(w["top"] for w in header) - 0.1, *row_rules]
        n_cells = (len(bounds) - 1) * (len(cuts) - 1)
        if n_cells > 10000 or len(bounds) > 501:
            continue
        occupied = set()
        for word in words:
            x, y = (word["x0"] + word["x1"]) / 2, (word["top"] + word["bottom"]) / 2
            if not (left <= x < right and bounds[0] <= y < bounds[-1]):
                continue
            col, row = bisect_right(cuts, x) - 1, bisect_right(bounds, y) - 1
            if (
                word["x0"] < cuts[col] - tolerance
                or word["x1"] > cuts[col + 1] + tolerance
                or word["top"] < bounds[row] - tolerance
                or word["bottom"] > bounds[row + 1] + tolerance
            ):
                break
            occupied.add((row, col))
        else:
            if len(occupied) == n_cells:
                consumed.update(row_rules[1:])
                yield GridCandidate(
                    [
                        (x0, y0, x1, y1)
                        for y0, y1 in zip(bounds, bounds[1:])
                        for x0, x1 in zip(cuts, cuts[1:])
                    ]
                )
