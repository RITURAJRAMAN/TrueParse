"""Constrain detector reading order before recognition and document assembly.

Only separated horizontal text regions with substantial x overlap introduce
precedence. Cross-column order and overlapping regions retain model priority.
"""

import heapq
import math

TEXT_LABELS = frozenset(
    {"text", "plain text", "paragraph_title", "doc_title", "title", "section_header"}
)


def constrain_detector_order(boxes):
    def box(index):
        value = boxes[index].get("coordinate")
        if not isinstance(value, (list, tuple)) or len(value) != 4:
            return None
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in value):
            return None
        if value[2] <= value[0] or value[3] <= value[1]:
            return None
        return value

    candidates = [i for i, item in enumerate(boxes) if item.get("label") in TEXT_LABELS and box(i)]
    edges = [set() for _ in boxes]
    degree = [0 for _ in boxes]
    for first in candidates:
        a = box(first)
        for second in candidates:
            b = box(second)
            if first == second or a[3] > b[1]:
                continue
            overlap = min(a[2], b[2]) - max(a[0], b[0])
            if overlap < 0.5 * min(a[2] - a[0], b[2] - b[0]):
                continue
            edges[first].add(second)
            degree[second] += 1
    ready = [i for i, count in enumerate(degree) if count == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        index = heapq.heappop(ready)
        order.append(index)
        for target in sorted(edges[index]):
            degree[target] -= 1
            if degree[target] == 0:
                heapq.heappush(ready, target)
    if len(order) != len(boxes):
        raise ValueError("Geometric reading-order constraints contain a cycle")
    changed = order != list(range(len(boxes)))
    result = []
    ordinal = 0
    for index in order:
        item = dict(boxes[index])
        if changed:
            item["predicted_order"] = item.get("order")
            item["predicted_position"] = index
            if item.get("order") is not None:
                ordinal += 1
                item["order"] = ordinal
        result.append(item)
    return result


class OrderedLayoutPredictor:
    """Instance-scoped adapter; no dependency files or global classes are patched."""

    def __init__(self, predictor):
        self.predictor = predictor

    def __getattr__(self, name):
        return getattr(self.predictor, name)

    def __call__(self, *args, **kwargs):
        for result in self.predictor(*args, **kwargs):
            result["boxes"] = constrain_detector_order(result["boxes"])
            yield result
