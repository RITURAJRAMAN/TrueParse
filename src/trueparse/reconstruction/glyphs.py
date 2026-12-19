"""Evidence-based repair of artificial word boundaries from zero-width letters."""

from collections import defaultdict
from io import BytesIO
from statistics import median

from ..ir import GlyphJoin


def embedded_font_widths(page, cache):
    """Read actual advances from embedded TrueType programs, without rewriting PDF data."""
    from fontTools.ttLib import TTFont, TTLibError
    from pdfminer.pdftypes import resolve1
    from pdfminer.psparser import literal_name

    needed = {
        char.get("fontname")
        for char in page.chars
        if len(char["text"]) == 1
        and char["text"].isalpha()
        and abs(char["x1"] - char["x0"]) < 0.001
    }
    if not needed:
        return {}
    result = {}
    ambiguous = set()
    for reference in resolve1(page.page_obj.resources.get("Font", {})).values():
        font = resolve1(reference)
        if not font.get("BaseFont"):
            continue
        name = literal_name(font["BaseFont"])
        if name not in needed:
            continue
        descendants = resolve1(font.get("DescendantFonts", []))
        descriptor = resolve1(
            (resolve1(descendants[0]) if descendants else font).get("FontDescriptor", {})
        )
        stream_reference = descriptor.get("FontFile2")
        if stream_reference is None:
            ambiguous.add(name)
            continue
        key = (name, getattr(stream_reference, "objid", id(stream_reference)))
        if key not in cache:
            cache[key] = {}
            stream = resolve1(stream_reference)
            if stream is None:
                continue
            data = stream.get_data()
            if len(data) > 16 * 1024 * 1024:
                continue
            try:
                with TTFont(BytesIO(data), lazy=True) as program:
                    units = program["head"].unitsPerEm
                    cmap = program.getBestCmap() or {}
                    advances = program["hmtx"].metrics
                    cache[key] = {
                        chr(code): advances[glyph][0] / units
                        for code, glyph in cmap.items()
                        if glyph in advances and 0 <= code <= 0x10FFFF
                    }
            except (TTLibError, KeyError, ValueError):
                # No trustworthy embedded metrics: the caller retains the raw text.
                continue
        advances = cache[key]
        if name in result and result[name] != advances:
            ambiguous.add(name)
        result[name] = advances
    return {name: widths for name, widths in result.items() if name not in ambiguous}


def letter_context(chars, font_widths=None):
    positions = {id(char): index for index, char in enumerate(chars)}
    samples = defaultdict(list)
    for left, right in zip(chars, chars[1:]):
        if (
            len(left["text"]) == 1
            and left["text"].isalpha()
            and abs(left["x1"] - left["x0"]) < 0.001
            and left.get("fontname") == right.get("fontname")
            and abs(left["size"] - right["size"]) < 0.01
            and abs(left["top"] - right["top"]) < 0.2
            and 0 < right["x0"] - left["x0"] <= left["size"] * 1.5
        ):
            samples[(left["text"], left.get("fontname"), round(left["size"], 2))].append(
                right["x0"] - left["x0"]
            )
    widths = {}
    for key, values in samples.items():
        width = median(values)
        if len(values) >= 2 and all(
            abs(value - width) <= max(0.2, width * 0.1) for value in values
        ):
            widths[key] = (width, "observed_repetition")
    for char in chars:
        advance = (font_widths or {}).get(char.get("fontname"), {}).get(char["text"])
        if advance and abs(char["x1"] - char["x0"]) < 0.001 and char["text"].isalpha():
            widths.setdefault(
                (char["text"], char.get("fontname"), round(char["size"], 2)),
                (advance * char["size"], "embedded_font"),
            )
    return positions, widths


def letter_joins(words, chars, context, barriers=()):
    positions, widths = context
    edits = []
    for previous, word in zip(words, words[1:]):
        if not previous.get("chars") or not word.get("chars"):
            continue
        left, right = previous["chars"][-1], word["chars"][0]
        metric = widths.get((left["text"], left.get("fontname"), round(left["size"], 2)))
        a, b = positions.get(id(left)), positions.get(id(right))
        if metric is None or a is None or b != a + 1:
            continue
        width, width_source = metric
        gap = right["x0"] - left["x0"]
        if (
            left.get("fontname") == right.get("fontname")
            and abs(left["size"] - right["size"]) < 0.01
            and abs(left["top"] - right["top"]) < 0.2
            and abs(gap - width) <= max(0.2, width * 0.1)
            and not any(
                edge.get("orientation") == "v"
                and left["x0"] < edge["x0"] <= right["x0"]
                and edge["top"] <= left["bottom"]
                and edge["bottom"] >= left["top"]
                for edge in barriers
            )
        ):
            edits.append(
                GlyphJoin(
                    kind="zero_width_letter_join",
                    source_word_indices=[previous["index"], word["index"]],
                    raw_text=previous["text"] + " " + word["text"],
                    normalized_text=previous["text"] + word["text"],
                    font_name=left.get("fontname") or "unknown",
                    font_size=left["size"],
                    observed_advance=gap,
                    inferred_letter_width=width,
                    width_source=width_source,
                )
            )
    return edits


def apply_word_joins(words, edits):
    pairs = set()
    for edit in edits:
        indices = (
            edit["source_word_indices"] if isinstance(edit, dict) else edit.source_word_indices
        )
        pairs.update(zip(indices, indices[1:]))
    parts = []
    previous = None
    for word in words:
        if previous is not None and (previous.index, word.index) in pairs:
            parts[-1] += word.text
        else:
            parts.append(word.text)
        previous = word
    return " ".join(parts)
