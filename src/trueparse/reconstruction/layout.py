"""Reconstruct content from source evidence before any output-specific rendering.

Whitespace cuts infer reading order; they do not certify semantic correctness.
Raw lines and words remain available separately from the reconstructed blocks.
"""

import re
from collections import Counter
from statistics import median
from unicodedata import bidirectional

from ..ir import TextBlock, TextSpan
from .glyphs import apply_word_joins


def bounds(items):
    return (
        min(item.bbox[0] for item in items),
        min(item.bbox[1] for item in items),
        max(item.bbox[2] for item in items),
        max(item.bbox[3] for item in items),
    )


def infer_gutters(page):
    body = [word for word in page.words if page.height * 0.1 < word.bbox[1] < page.height * 0.9]
    if len(body) < 40:
        return []
    scale = median(max(1, word.bbox[3] - word.bbox[1]) for word in body)
    cuts = []
    for gap, cut in projection_gaps(body, 0):
        if gap < max(6, scale * 0.65):
            break
        left, right = [w for w in body if w.bbox[2] < cut], [w for w in body if w.bbox[0] > cut]
        if min(len(left), len(right)) < 20 or any(
            abs(cut - other) < page.width * 0.18 for other in cuts
        ):
            continue
        if (
            min(bounds(left)[2] - bounds(left)[0], bounds(right)[2] - bounds(right)[0])
            < page.width * 0.15
        ):
            continue
        cuts.append(cut)
    return sorted(cuts)


def horizontal_rules(native, unit, origin, width):
    rows = {}
    for edge in native.edges:
        if edge.get("orientation") == "h":
            y = round((edge["top"] - origin[1]) * unit, 1)
            rows.setdefault(y, []).append(
                ((edge["x0"] - origin[0]) * unit, (edge["x1"] - origin[0]) * unit)
            )
    rules = []
    for y, intervals in sorted(rows.items()):
        intervals.sort()
        start, end = intervals[0]
        for left, right in intervals[1:]:
            if left > end + 2:
                if end - start >= width * 0.6:
                    rules.append((start, y, end, y))
                start = left
            end = max(end, right)
        if end - start >= width * 0.6:
            rules.append((start, y, end, y))
    return rules


def split_line_words(words, gutters=()):
    """Do not merge aligned lines across a gutter into one text block."""
    if not words:
        return []
    words = sorted(words, key=lambda word: word.bbox[0])
    height = median(max(1, word.bbox[3] - word.bbox[1]) for word in words)
    groups = [[words[0]]]
    for word in words[1:]:
        if word.bbox[0] - groups[-1][-1].bbox[2] > max(12, height * 1.8) or any(
            groups[-1][-1].bbox[2] <= cut <= word.bbox[0] for cut in gutters
        ):
            groups.append([])
        groups[-1].append(word)
    return groups


def projection_gaps(items, axis):
    intervals = sorted((item.bbox[axis], item.bbox[axis + 2]) for item in items)
    end = intervals[0][1]
    gaps = []
    for start, stop in intervals[1:]:
        if start > end:
            gaps.append((start - end, (start + end) / 2))
        end = max(end, stop)
    return sorted(gaps, reverse=True)


def reading_order(items, gutters=(), rules=(), *, rtl=False):
    """Recursive whitespace cuts: column-major inside full-width page bands.

    The path records vertical cuts only, so paragraph grouping cannot join the
    bottom of one column to the top of the next. A bounded depth handles malformed
    or adversarial geometry without exhausting the Python call stack.
    """
    if not items:
        return []
    scale = median(max(1, item.bbox[3] - item.bbox[1]) for item in items)

    def visit(group, path, depth):
        if len(group) < 2 or depth >= 64:
            return [(item, path) for item in sorted(group, key=lambda e: (e.bbox[1], e.bbox[0]))]
        box = bounds(group)
        for rule in rules:
            y = rule[1]
            if not (box[1] < y < box[3] and rule[0] <= box[0] + 3 and rule[2] >= box[2] - 3):
                continue
            top = [item for item in group if item.bbox[3] <= y]
            bottom = [item for item in group if item.bbox[1] >= y]
            if (
                top
                and bottom
                and len(top) + len(bottom) == len(group)
                and min(item.bbox[1] for item in bottom) - max(item.bbox[3] for item in top)
                >= scale * 1.5
            ):
                return visit(top, path, depth + 1) + visit(bottom, path, depth + 1)
        horizontal = projection_gaps(group, 1)
        if horizontal and horizontal[0][0] >= scale * 2.5:
            _, split = horizontal[0]
            return visit(
                [item for item in group if item.bbox[3] <= split], path, depth + 1
            ) + visit([item for item in group if item.bbox[1] >= split], path, depth + 1)
        for gap, split in projection_gaps(group, 0):
            if gap < max(12, scale * 1.5) and not any(
                abs(split - cut) <= gap / 2 for cut in gutters
            ):
                continue
            left = [item for item in group if item.bbox[2] <= split]
            right = [item for item in group if item.bbox[0] >= split]
            # A list marker or isolated value is not a newspaper column.
            if (
                min(bounds(left)[2] - bounds(left)[0], bounds(right)[2] - bounds(right)[0])
                < 3 * scale
            ):
                continue
            columns = (right, left) if rtl else (left, right)
            return visit(columns[0], path + (0,), depth + 1) + visit(
                columns[1], path + (1,), depth + 1
            )
        gaps = projection_gaps(group, 1)
        if gaps:
            _, split = gaps[0]
            top = [item for item in group if item.bbox[3] <= split]
            bottom = [item for item in group if item.bbox[1] >= split]
            return visit(top, path, depth + 1) + visit(bottom, path, depth + 1)
        return [(item, path) for item in sorted(group, key=lambda e: (e.bbox[1], e.bbox[0]))]

    return visit(items, (), 0)


def mark_repeated_margins(pages):
    matches = {}
    for page in pages:
        if page.height <= 0 or page.status == "failed":
            continue
        for block in page.content_blocks:
            if block.bbox[3] <= page.height * 0.08:
                side = "header"
            elif block.bbox[1] >= page.height * 0.92:
                side = "footer"
            else:
                continue
            text = " ".join(block.display_text.casefold().split())
            if 4 <= len(text) <= 160 and any(c.isalpha() for c in text):
                position = round(block.bbox[1] / page.height, 2)
                matches.setdefault((side, position, text), []).append((page.index, block))
    for (side, _, _), occurrences in matches.items():
        if len({index for index, _ in occurrences}) >= 3:
            for _, block in occurrences:
                block.repeated_margin = side


def _fragment(block, words, ordinal):
    indices = [word.index for word in words]
    edits = [edit for edit in block.normalizations if set(edit.source_word_indices) <= set(indices)]
    text = " ".join(word.text for word in words)
    normalized = apply_word_joins(words, edits)
    return block.model_copy(
        update={
            "id": f"{block.id}:fragment{ordinal}",
            "raw_text": text,
            "normalized_text": normalized if edits else None,
            "normalizations": edits,
            "bbox": bounds(words),
            "source_word_indices": indices,
            "source_block_ids": [block.id],
        }
    )


def reconstruct_layout(page):
    """Assign each native word to a table or a content block, never both."""
    owned = {index for table in page.tables for index in table.source_word_indices}
    page.column_gutters = infer_gutters(page)
    owned.update(
        index
        for region in page.visual_elements
        if region.selected and region.type == "recognition"
        for index in region.source_word_indices
    )
    by_index = {word.index: word for word in page.words}
    sizes = [word.font_size for word in page.words if word.font_size]
    body_size = median(sizes) if sizes else 10
    fonts = Counter((word.font_name or "").split("+")[-1].lower() for word in page.words)
    body_font, body_font_count = fonts.most_common(1)[0] if fonts else ("", 0)
    # Corporate PDFs sometimes typeset body copy in a SemiBold/DemiBold face; avoid
    # promoting every line to a heading or bold span when that font dominates the page.
    body_font_is_weighted_prose = "bold" in body_font and body_font_count >= 40
    # Detector regions inform boundaries/roles even when native text wins over OCR.
    regions = sorted(
        (region for region in page.visual_elements if region.source_word_indices),
        key=lambda region: (region.bbox[2] - region.bbox[0]) * (region.bbox[3] - region.bbox[1]),
    )
    word_region = {}
    for region in regions:
        for index in region.source_word_indices:
            word_region.setdefault(index, region)
    fragments = []
    for block in page.blocks:
        groups = []
        previous_region = None
        for index in block.source_word_indices:
            if index in owned:
                previous_region = None
                continue
            region = word_region.get(index)
            region_id = region.id if region else "native"
            if not groups or previous_region != region_id:
                groups.append([])
            groups[-1].append(by_index[index])
            previous_region = region_id
        for ordinal, group in enumerate(groups):
            gutters = (
                page.column_gutters
                if page.height * 0.1 < group[0].bbox[1] < page.height * 0.9
                else ()
            )
            for part in split_line_words(group, gutters):
                fragment = _fragment(block, part, len(fragments))
                region = word_region.get(part[0].index)
                region_role = region.role.lower() if region else ""
                font_size = median(word.font_size or body_size for word in part)
                bold = sum(
                    "bold" in (wfont := (word.font_name or "").split("+")[-1].lower())
                    and not (body_font_is_weighted_prose and wfont == body_font)
                    for word in part
                ) / len(part)
                heavier = "light" in body_font and all(
                    (word.font_name or "").split("+")[-1].lower()
                    == body_font.replace("-light", "").replace("light", "")
                    for word in part
                )
                text = fragment.display_text.strip()
                if text.isdigit() and (
                    fragment.bbox[1] > page.height * 0.9 or fragment.bbox[3] < page.height * 0.08
                ):
                    fragment.role = "page_number"
                elif fragment.bbox[1] > page.height * 0.94:
                    fragment.role = "page_footer"
                elif (
                    font_size < body_size * 0.85
                    and fragment.bbox[1] > page.height * 0.8
                    and re.match(r"^\d+\s", text)
                ):
                    fragment.role = "footnote"
                elif region_role == "abandon" and fragment.bbox[3] < page.height * 0.1:
                    fragment.role = "page_header"
                elif region_role in {"title", "section_header", "section header"} or (
                    len(text) < 160
                    and (
                        font_size >= body_size * 1.15
                        or (
                            (bold >= 0.8 or heavier)
                            and font_size >= body_size * 0.8
                            and fragment.bbox[1] >= page.height * 0.08
                            and not text.endswith((".", ";", ","))
                        )
                    )
                ):
                    fragment.role = "heading"
                    fragment.heading_level = 1 if font_size >= body_size * 1.4 else 2
                elif "caption" in region_role:
                    fragment.role = "caption"
                elif re.match(r"^(?:[•●▪]|\(?\d+[.)]|\([ivxlcdm]+\))\s", text, re.I):
                    fragment.role = "list_item"
                else:
                    fragment.role = "paragraph"
                fragments.append(fragment)
    items = [
        *fragments,
        *page.tables,
        *(region for region in page.visual_elements if region.selected),
    ]
    directions = Counter(
        direction
        for word in page.words
        for char in word.text
        if (direction := bidirectional(char)) in {"L", "R", "AL"}
    )
    rtl = directions["R"] + directions["AL"] > 2 * directions["L"]
    ordered = reading_order(items, page.column_gutters, page.horizontal_rules, rtl=rtl)
    content = []
    order = []
    previous = None
    previous_path = None
    for item, path in ordered:
        if not isinstance(item, TextBlock):
            order.append(item.id)
            previous = None
            continue
        words = [by_index[index] for index in item.source_word_indices]
        region_ids = {
            word_region[index].id for index in item.source_word_indices if index in word_region
        }
        previous_regions = (
            {
                word_region[index].id
                for index in previous.source_word_indices
                if index in word_region
            }
            if previous
            else set()
        )
        line_height = median(max(1, word.bbox[3] - word.bbox[1]) for word in words)
        gap = item.bbox[1] - previous.bbox[3] if previous else float("inf")
        aligned = previous and abs(item.bbox[0] - previous.bbox[0]) <= line_height * 1.5
        if (
            previous
            and item.role == "paragraph"
            and previous.role in {"paragraph", "list_item"}
            and previous_path == path
            and region_ids == previous_regions
            and aligned
            and -line_height * 0.15 <= gap <= line_height * 0.65
        ):
            separator = "" if previous.display_text.endswith("-") else " "
            text = previous.display_text + separator + item.display_text
            previous.raw_text += "\n" + item.raw_text
            previous.normalized_text = text
            previous.bbox = bounds([previous, item])
            previous.source_word_indices.extend(item.source_word_indices)
            previous.source_block_ids.extend(item.source_block_ids)
            previous.normalizations.extend(item.normalizations)
        else:
            item.id = f"{item.source_block_ids[0]}:content{len(content)}"
            content.append(item)
            order.append(item.id)
            previous = item
            previous_path = path
    # This invariant detects upstream ownership bugs; it is not text deduplication.
    assigned = [index for block in content for index in block.source_word_indices]
    expected = [word.index for word in page.words if word.index not in owned]
    if Counter(assigned) != Counter(expected):
        raise ValueError("Content reconstruction did not preserve native word ownership")
    for block in content:
        pairs = {
            pair
            for edit in block.normalizations
            for pair in zip(edit.source_word_indices, edit.source_word_indices[1:])
        }
        spans = []
        previous_word = None
        for index in block.source_word_indices:
            word = by_index[index]
            font = (word.font_name or "").split("+")[-1].lower()
            bold = "bold" in font and not (body_font_is_weighted_prose and font == body_font)
            italic = "italic" in font or "oblique" in font
            separator = " " if previous_word else ""
            if previous_word and (
                (previous_word.index, index) in pairs
                or (previous_word.text.endswith("-") and word.bbox[1] > previous_word.bbox[1] + 3)
            ):
                separator = ""
            if spans and (spans[-1].bold, spans[-1].italic) == (bold, italic):
                spans[-1].text += separator + word.text
                spans[-1].source_word_indices.append(index)
            else:
                spans.append(
                    TextSpan(
                        text=separator + word.text,
                        bold=bold,
                        italic=italic,
                        source_word_indices=[index],
                    )
                )
            previous_word = word
        block.spans = spans
        block.normalized_text = "".join(span.text for span in spans)
    page.content_blocks = content
    heading_sizes = sorted(
        {
            round(median(by_index[i].font_size or body_size for i in block.source_word_indices), 1)
            for block in content
            if block.role == "heading"
        },
        reverse=True,
    )
    for block in content:
        if block.role == "heading":
            size = round(
                median(by_index[i].font_size or body_size for i in block.source_word_indices), 1
            )
            block.heading_level = min(6, heading_sizes.index(size) + 1)
            if re.match(r"^\([ivxlcdm]+\)\s", block.display_text, re.I):
                block.heading_level = max(3, block.heading_level)
    page.reading_order = order
    page.structure_method = "whitespace_regions_v1"
