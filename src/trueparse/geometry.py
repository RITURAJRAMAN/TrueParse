"""Coordinates in the rotated, top-left MediaBox frame used by native extraction."""

import math


def native_box(box, origin, unit):
    x0, top, x1, bottom = box
    if not all(math.isfinite(value) for value in box) or x1 < x0 or bottom < top:
        raise ValueError("Invalid PDF bounding box")
    x, y = origin
    result = ((x0 - x) * unit, (top - y) * unit, (x1 - x) * unit, (bottom - y) * unit)
    if not all(math.isfinite(value) for value in result):
        raise ValueError("PDF bounding box exceeds coordinate range")
    return result


def intersection(left, right):
    x0, top = max(left[0], right[0]), max(left[1], right[1])
    x1, bottom = min(left[2], right[2]), min(left[3], right[3])
    return (x0, top, x1, bottom) if x0 <= x1 and top <= bottom else None


def crop_in_native_frame(media, crop, rotation, unit):
    """Convert a PDF user-space CropBox to rotated top-left coordinates."""
    mx0, my0, mx1, my1 = media
    x0, y0, x1, y1 = crop
    if rotation == 90:
        box = (y0 - my0, x0 - mx0, y1 - my0, x1 - mx0)
    elif rotation == 180:
        box = (mx1 - x1, y0 - my0, mx1 - x0, y1 - my0)
    elif rotation == 270:
        box = (my1 - y1, mx1 - x1, my1 - y0, mx1 - x0)
    else:
        box = (x0 - mx0, my1 - y1, x1 - mx0, my1 - y0)
    return native_box(box, (0, 0), unit)
