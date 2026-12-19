"""Detect compact, aligned label-and-value tables without vector rules."""

from statistics import median

from .numbers import numeric_token
from .partial_rules import GridCandidate


def borderless_grids(words):
    if not words:
        return
    height = median(word["bottom"] - word["top"] for word in words)
    if height <= 0:
        return
    lines = []
    for word in sorted(words, key=lambda w: (w["top"], w["x0"])):
        if not lines or word["top"] - lines[-1][0]["top"] > height / 4:
            lines.append([])
        lines[-1].append(word)

    def make_grid(run):
        if len(run) < 3:
            return None
        left = max(row[0] for row in run)
        right = min(row[1] for row in run)
        if right - left < height:
            return None
        x0 = min(row[2][0]["x0"] for row in run) - 0.1
        x1 = max(row[2][-1]["x1"] for row in run) + 0.1
        cut = (left + right) / 2
        bounds = [min(w["top"] for w in run[0][2]) - 0.1]
        for previous, current in zip(run, run[1:]):
            bottom = max(w["bottom"] for w in previous[2])
            top = min(w["top"] for w in current[2])
            if bottom >= top:
                return None
            bounds.append((bottom + top) / 2)
        bounds.append(max(w["bottom"] for w in run[-1][2]) + 0.1)
        return GridCandidate(
            [
                (a, y0, b, y1)
                for y0, y1 in zip(bounds, bounds[1:])
                for a, b in ((x0, cut), (cut, x1))
            ]
        )

    run = []
    for line in [*lines, []]:
        line.sort(key=lambda w: w["x0"])
        candidate = None
        if 2 <= len(line) <= 9:
            label, value = line[:-1], line[-1]
            left = max(w["x1"] for w in label)
            if (
                any(c.isalpha() for w in label for c in w["text"])
                and numeric_token(value["text"])
                and value["x0"] - left >= height * 1.5
            ):
                candidate = (left, value["x0"], line)
        if run and (
            candidate is None
            or len(run) == 500
            or abs(line[0]["x0"] - run[0][2][0]["x0"]) > height / 2
            or abs(line[-1]["x1"] - run[0][2][-1]["x1"]) > height / 2
            or line[0]["top"] - run[-1][2][0]["top"] > height * 2.5
        ):
            grid = make_grid(run)
            if grid is not None:
                yield grid
            run = []
        if candidate is not None:
            run.append(candidate)
