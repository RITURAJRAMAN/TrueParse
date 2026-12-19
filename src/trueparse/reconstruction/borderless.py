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
        cuts = []
        for index in range(len(run[0][0])):
            left = max(row[0][index] for row in run)
            right = min(row[1][index] for row in run)
            if right - left < height * 0.5:
                return None
            cuts.append((left + right) / 2)
        x0 = min(row[2][0]["x0"] for row in run) - 0.1
        x1 = max(row[2][-1]["x1"] for row in run) + 0.1
        x_bounds = [x0, *cuts, x1]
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
                for a, b in zip(x_bounds, x_bounds[1:])
            ]
        )

    run = []
    for line in [*lines, []]:
        line.sort(key=lambda w: w["x0"])
        candidate = None
        if 2 <= len(line) <= 30:
            groups = []
            for word in line:
                if groups and word["x0"] - groups[-1][-1]["x1"] < height * 0.45:
                    groups[-1].append(word)
                else:
                    groups.append([word])
            splits = []
            for index in range(len(groups) - 1, 0, -1):
                text = "".join(word["text"] for word in groups[index])
                if not numeric_token(text) and text not in {"-", "—", "–", "$-", "$—"}:
                    break
                if groups[index][0]["x0"] - groups[index - 1][-1]["x1"] < height * 0.75:
                    break
                splits.append(index)
            splits.reverse()
            if (
                splits
                and any(
                    c.isalpha()
                    for group in groups[: splits[0]]
                    for word in group
                    for c in word["text"]
                )
                and (
                    len(splits) > 1
                    or groups[splits[0]][0]["x0"] - groups[splits[0] - 1][-1]["x1"] >= height * 1.5
                )
            ):
                candidate = (
                    [groups[i - 1][-1]["x1"] for i in splits],
                    [groups[i][0]["x0"] for i in splits],
                    line,
                )
        if run and (
            candidate is None
            or len(run) == 500
            or len(candidate[0]) != len(run[0][0])
            or abs(line[0]["x0"] - run[0][2][0]["x0"]) > height / 2
            or abs(line[-1]["x1"] - run[0][2][-1]["x1"]) > height / 2
            or line[0]["top"] - run[-1][2][0]["top"] > height * 3.5
        ):
            grid = make_grid(run)
            if grid is not None:
                yield grid
            run = []
        if candidate is not None:
            run.append(candidate)
