import re
from collections import defaultdict
from statistics import median


def numeric_context(chars):
    widths = defaultdict(list)
    for char in chars:
        width = char["x1"] - char["x0"]
        if char["text"] in "0123456789" and len(char["text"]) == 1 and width > 0:
            widths[(char.get("fontname"), round(char["size"], 2))].append(width)
    advances = {}
    for key, values in widths.items():
        typical = median(values)
        if len(values) >= 3 and all(abs(v - typical) <= typical * 0.1 for v in values):
            advances[key] = typical
    return advances, [c for c in chars if c["text"].isspace()]


def reconstruct_numeric_line(words, chars, barriers=(), *, context=None):
    """Join fragments only when a zero-width digit explains the exact gap.

    Retain input records unchanged. Do not infer values or remove ordinary spaces.
    """
    advances, spaces = context if context is not None else numeric_context(chars)
    segments, edits = [], []
    previous = None
    for word in words:
        join = False
        evidence = None
        if previous and previous.get("chars") and word.get("chars"):
            left, right = previous["chars"][-1], word["chars"][0]
            key = (left.get("fontname"), round(left["size"], 2))
            advance = advances.get(key)
            tolerance = max(0.15, left["size"] * 0.025)
            numeric = re.fullmatch(r"[0-9][0-9,.]*", previous["text"]) and re.fullmatch(
                r"[0-9][0-9,.]*", word["text"]
            )
            gap = right["x0"] - left["x0"]
            same_style = key == (right.get("fontname"), round(right["size"], 2))
            same_line = abs(left["top"] - right["top"]) <= tolerance
            explicit_space = (
                any(
                    c["text"].isspace()
                    and left["x0"] <= c["x0"] < right["x0"]
                    and abs(c["top"] - left["top"]) <= tolerance
                    for c in spaces
                )
                if numeric and advance
                else True
            )
            ruled_boundary = (
                any(
                    edge.get("orientation") == "v"
                    and left["x0"] < edge["x0"] <= right["x0"]
                    and edge["top"] <= left["bottom"]
                    and edge["bottom"] >= left["top"]
                    for edge in barriers
                )
                if numeric and advance
                else True
            )
            join = bool(
                numeric
                and advance
                and same_style
                and same_line
                and left["text"] in "0123456789"
                and len(left["text"]) == 1
                and abs(left["x1"] - left["x0"]) < 0.001
                and abs(gap - advance) <= tolerance
                and not explicit_space
                and not ruled_boundary
            )
            if join:
                evidence = {
                    "kind": "zero_width_digit_join",
                    "source_word_indices": [previous["index"], word["index"]],
                    "raw_text": previous["text"] + " " + word["text"],
                    "normalized_text": previous["text"] + word["text"],
                    "font_name": left.get("fontname") or "unknown",
                    "font_size": left["size"],
                    "observed_advance": gap,
                    "inferred_digit_width": advance,
                }
        if join:
            segments[-1] += word["text"]
            edits.append(evidence)
        else:
            segments.append(word["text"])
        previous = word
    return " ".join(segments), edits
