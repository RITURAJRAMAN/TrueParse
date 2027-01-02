"""Pure ONNX Runtime wrapper for PP-DocLayoutV4 (zero PyTorch, zero PaddlePaddle)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .reading_order import constrain_detector_order

DEFAULT_INPUT_SIZE = (800, 800)  # (height, width)
DEFAULT_THRESHOLD = 0.5

# Default 25-class fallback mapping matching PP-DocLayoutV4 config.json.
DEFAULT_ID2LABEL: dict[int, str] = {
    0: "abstract",
    1: "algorithm",
    2: "aside_text",
    3: "chart",
    4: "content",
    5: "formula",
    6: "doc_title",
    7: "figure_title",
    8: "footer",
    9: "footer",
    10: "footnote",
    11: "formula_number",
    12: "header",
    13: "header",
    14: "image",
    15: "formula",
    16: "number",
    17: "paragraph_title",
    18: "reference",
    19: "reference_content",
    20: "seal",
    21: "table",
    22: "text",
    23: "text",
    24: "vision_footnote",
}

CANONICAL_LABELS: dict[str, str] = {
    "doc_title": "title",
    "paragraph_title": "title",
    "title": "title",
    "section_header": "title",
    "table": "table",
    "formula": "formula",
    "display_formula": "formula",
    "inline_formula": "formula",
    "formula_number": "formula",
    "chart": "chart",
    "image": "figure",
    "figure": "figure",
    "seal": "figure",
    "header_image": "figure",
    "footer_image": "figure",
    "figure_title": "caption",
    "table_title": "caption",
    "caption": "caption",
    "header": "header",
    "footer": "footer",
    "number": "footer",
    "footnote": "footnote",
    "vision_footnote": "footnote",
    "vertical_text": "text",
}


def canonicalize_label(raw_label: str) -> str:
    """Map a PP-DocLayoutV4 raw class name to TrueParse's canonical region category."""
    return CANONICAL_LABELS.get(raw_label.strip().lower(), "text")


@dataclass(frozen=True)
class LayoutRegion:
    """Single detected layout region ordered for reading."""

    index: int
    raw_label: str
    label: str
    score: float
    bbox_pixels: tuple[float, float, float, float]
    order: int
    quad_points: tuple[tuple[float, float], ...] | None = None


@dataclass(frozen=True)
class WarpParams:
    """Page-level geometry predicted by PP-DocLayoutV4."""

    roll_deg: float = 0.0
    roll_quadrant_conf: float = 0.0
    shear_deg: float = 0.0
    kx: float = 0.0
    ky: float = 0.0


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x.astype(np.float32, copy=False), -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _load_config(
    model_dir: Path,
) -> tuple[dict[int, str], tuple[int, int], float, list[float], list[float]]:
    id2label = dict(DEFAULT_ID2LABEL)
    input_size = DEFAULT_INPUT_SIZE
    rescale_factor = 1.0 / 255.0
    mean = [0.0, 0.0, 0.0]
    std = [1.0, 1.0, 1.0]

    config_path = model_dir / "config.json"
    if config_path.is_file():
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        raw_map = cfg.get("id2label")
        if isinstance(raw_map, dict) and raw_map:
            id2label = {int(k): str(v) for k, v in raw_map.items()}
    else:
        infer_yml = model_dir / "inference.yml"
        if infer_yml.is_file():
            import yaml

            yml_cfg = yaml.safe_load(infer_yml.read_text(encoding="utf-8")) or {}
            label_list = yml_cfg.get("label_list")
            if isinstance(label_list, list) and label_list:
                id2label = {idx: str(name) for idx, name in enumerate(label_list)}

    preprocessor_path = model_dir / "preprocessor_config.json"
    if preprocessor_path.is_file():
        prep = json.loads(preprocessor_path.read_text(encoding="utf-8"))
        size = prep.get("size")
        if isinstance(size, dict) and "height" in size and "width" in size:
            input_size = (int(size["height"]), int(size["width"]))
        if prep.get("do_rescale", True) and "rescale_factor" in prep:
            rescale_factor = float(prep["rescale_factor"])
        elif not prep.get("do_rescale", True):
            rescale_factor = 1.0
        if prep.get("do_normalize", False):
            mean = [float(v) for v in prep.get("image_mean", mean)]
            std = [float(v) for v in prep.get("image_std", std)]

    return id2label, input_size, rescale_factor, mean, std


def preprocess_rgb_batch(
    images: list[np.ndarray],
    *,
    input_size: tuple[int, int] = DEFAULT_INPUT_SIZE,
    rescale_factor: float = 1.0 / 255.0,
    mean: list[float] | tuple[float, ...] = (0.0, 0.0, 0.0),
    std: list[float] | tuple[float, ...] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """Resize RGB uint8 images and stack into ``(B, 3, H, W)`` float32 ``pixel_values``."""
    import cv2

    target_h, target_w = input_size
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    apply_norm = not (np.all(mean_arr == 0.0) and np.all(std_arr == 1.0))

    batch = np.empty((len(images), 3, target_h, target_w), dtype=np.float32)
    for idx, rgb in enumerate(images):
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"Expected RGB image (H, W, 3), got shape {rgb.shape}")
        if rgb.shape[0] != target_h or rgb.shape[1] != target_w:
            resized = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
        else:
            resized = rgb
        arr = resized.astype(np.float32) * np.float32(rescale_factor)
        if apply_norm:
            arr = (arr - mean_arr) / std_arr
        batch[idx] = np.transpose(arr, (2, 0, 1))
    return batch


def _find_dfs_cycle(num_nodes: int, edges: dict[tuple[int, int], float]) -> list[int] | None:
    """Return the first directed cycle found by deterministic DFS, or None."""
    adj: list[list[int]] = [[] for _ in range(num_nodes)]
    for u, v in edges:
        adj[u].append(v)
    for lst in adj:
        lst.sort()

    state = [0] * num_nodes  # 0=unvisited, 1=on stack, 2=done
    stack: list[int] = []
    pos: dict[int, int] = {}

    for start in range(num_nodes):
        if state[start] != 0:
            continue
        frames: list[tuple[int, int]] = [(start, 0)]
        state[start] = 1
        pos[start] = len(stack)
        stack.append(start)
        while frames:
            node, idx = frames[-1]
            if idx < len(adj[node]):
                frames[-1] = (node, idx + 1)
                nxt = adj[node][idx]
                if state[nxt] == 0:
                    state[nxt] = 1
                    pos[nxt] = len(stack)
                    stack.append(nxt)
                    frames.append((nxt, 0))
                elif state[nxt] == 1:
                    return stack[pos[nxt] :]
            else:
                state[node] = 2
                stack.pop()
                pos.pop(node, None)
                frames.pop()
    return None


def _remove_cycles(num_nodes: int, edges: dict[tuple[int, int], float]) -> list[tuple[int, int]]:
    """Drop the weakest edge of each DFS cycle until the successor graph is a DAG."""
    remaining = dict(edges)
    while True:
        cycle = _find_dfs_cycle(num_nodes, remaining)
        if cycle is None:
            return list(remaining)
        cycle_edges = zip(cycle, cycle[1:] + cycle[:1])
        weakest = min(cycle_edges, key=remaining.__getitem__)
        del remaining[weakest]


def _connected_components_undirected(
    num_nodes: int, edges: list[tuple[int, int]]
) -> list[list[int]]:
    parent = list(range(num_nodes))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            if ru < rv:
                parent[rv] = ru
            else:
                parent[ru] = rv

    groups: dict[int, list[int]] = {}
    for node in range(num_nodes):
        groups.setdefault(find(node), []).append(node)
    return list(groups.values())


def _topological_sort_borda(
    num_nodes: int, edges: list[tuple[int, int]], relative_scores: np.ndarray
) -> list[int]:
    """Kahn's topological sort breaking ties with Borda votes over relative-order scores."""
    in_degree = [0] * num_nodes
    adj: list[list[int]] = [[] for _ in range(num_nodes)]
    for u, v in edges:
        adj[u].append(v)
        in_degree[v] += 1

    candidates = [node for node in range(num_nodes) if in_degree[node] == 0]
    order: list[int] = []
    while candidates:
        if len(candidates) == 1:
            best = candidates[0]
        else:
            best, best_score = None, -1.0
            for candidate in candidates:
                score = sum(
                    float(relative_scores[candidate, other])
                    for other in candidates
                    if other != candidate
                )
                if score > best_score or (
                    score == best_score and (best is None or candidate < best)
                ):
                    best_score = score
                    best = candidate
        candidates.remove(best)
        order.append(best)
        for nxt in adj[best]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                candidates.append(nxt)
    if len(order) < num_nodes:
        seen = set(order)
        order.extend(node for node in range(num_nodes) if node not in seen)
    return order


def decode_v4_reading_order(
    relative_logits: np.ndarray,
    successor_logits: np.ndarray,
) -> np.ndarray:
    """Pure-NumPy port of PPDocLayoutV4ImageProcessor._decode_reading_order (S2R + Kahn)."""
    num_boxes = int(successor_logits.shape[0])
    if num_boxes <= 1:
        return np.zeros(num_boxes, dtype=np.int64)

    edges = {
        (i, j): float(successor_logits[i, j])
        for i in range(num_boxes)
        for j in range(num_boxes)
        if i != j and successor_logits[i, j] > 0
    }
    dag_edges = _remove_cycles(num_boxes, edges)
    components = _connected_components_undirected(num_boxes, dag_edges)

    rel_scores = _sigmoid(relative_logits)
    np.fill_diagonal(rel_scores, 0.0)
    node_votes = rel_scores.sum(axis=0)

    component_orders: list[list[int]] = []
    for component in components:
        if len(component) == 1:
            component_orders.append(list(component))
            continue
        nodes = sorted(component)
        local_idx = {node: pos for pos, node in enumerate(nodes)}
        local_edges = [
            (local_idx[u], local_idx[v]) for u, v in dag_edges if u in local_idx and v in local_idx
        ]
        local_scores = rel_scores[np.ix_(nodes, nodes)]
        local_order = _topological_sort_borda(len(nodes), local_edges, local_scores)
        component_orders.append([nodes[pos] for pos in local_order])

    component_orders.sort(key=lambda comp: float(np.mean(node_votes[comp])))
    ranks = np.zeros(num_boxes, dtype=np.int64)
    for rank, node in enumerate(n for comp in component_orders for n in comp):
        ranks[node] = rank
    return ranks


def decode_v4_quad_boxes(
    pred_boxes: np.ndarray,
    img_w: int,
    img_h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode normalized ``(N, 10)`` V4 boxes into pixel quads ``(N, 4, 2)`` and AABB ``(N, 4)``."""
    cx = pred_boxes[..., 0:1]
    cy = pred_boxes[..., 1:2]
    deltas = pred_boxes[..., 2:10].reshape(*pred_boxes.shape[:-1], 4, 2)
    # Broadcast center (N, 1, 1) against 4 corner offsets (N, 4, 1).
    cx_b = np.expand_dims(cx, -2) if pred_boxes.ndim == 2 else cx[..., None]
    cy_b = np.expand_dims(cy, -2) if pred_boxes.ndim == 2 else cy[..., None]
    xs = cx_b + deltas[..., 0:1] - 0.5
    ys = cy_b + deltas[..., 1:2] - 0.5
    qx = np.clip(xs * float(img_w), 0.0, float(img_w))
    qy = np.clip(ys * float(img_h), 0.0, float(img_h))
    quads = np.concatenate([qx, qy], axis=-1).astype(np.float32)
    x0 = quads[..., 0].min(axis=-1)
    y0 = quads[..., 1].min(axis=-1)
    x1 = quads[..., 0].max(axis=-1)
    y1 = quads[..., 1].max(axis=-1)
    boxes_px = np.stack([x0, y0, x1, y1], axis=-1)
    return quads, boxes_px


def rectify_page_rgb(
    rgb: np.ndarray,
    warp: WarpParams,
    *,
    min_roll_deg: float = 1.5,
    min_conf: float = 0.9,
) -> tuple[np.ndarray, int, float]:
    """Apply quarter-turn rotation and/or small roll deskew from V4 ``warp_params``.

    Returns ``(rectified_rgb, quarter_turn_cw_deg, applied_roll_deg)``.
    """
    import cv2

    if warp.roll_quadrant_conf < min_conf:
        return rgb, 0, 0.0
    roll = float(warp.roll_deg)
    # V4 roll_deg is CCW angle from upright (+90 = CCW 90, -90 = CW 90, +5 = tilted 5 deg CCW).
    quarter_ccw = (int(round(roll / 90.0)) % 4) * 90
    residual_ccw = roll - (round(roll / 90.0) * 90.0)
    out = rgb
    corrected_cw = 0
    if quarter_ccw == 90:
        out = np.ascontiguousarray(cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE))
        corrected_cw = 270
    elif quarter_ccw == 180:
        out = np.ascontiguousarray(cv2.rotate(out, cv2.ROTATE_180))
        corrected_cw = 180
    elif quarter_ccw == 270:
        out = np.ascontiguousarray(cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE))
        corrected_cw = 90

    applied_residual = 0.0
    if abs(residual_ccw) > min_roll_deg and abs(residual_ccw) <= 30.0:
        h, w = out.shape[:2]
        center = (w / 2.0, h / 2.0)
        # cv2.getRotationMatrix2D uses positive angles for CCW, so pass -residual_ccw to undo tilt.
        mat = cv2.getRotationMatrix2D(center, -residual_ccw, 1.0)
        out = np.ascontiguousarray(
            cv2.warpAffine(
                out,
                mat,
                (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )
        )
        applied_residual = residual_ccw
    return out, corrected_cw, applied_residual


def _box_iou(
    a: list[float] | tuple[float, float, float, float],
    b: list[float] | tuple[float, float, float, float],
) -> float:
    ix0 = max(float(a[0]), float(b[0]))
    iy0 = max(float(a[1]), float(b[1]))
    ix1 = min(float(a[2]), float(b[2]))
    iy1 = min(float(a[3]), float(b[3]))
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def _dedupe_overlapping_raw_boxes(
    raw_boxes: list[dict[str, Any]],
    *,
    iou_threshold: float = 0.85,
) -> list[dict[str, Any]]:
    """Drop near-identical multi-label duplicate boxes while preserving reading order."""
    if len(raw_boxes) < 2:
        return raw_boxes
    by_score = sorted(
        range(len(raw_boxes)), key=lambda i: float(raw_boxes[i]["score"]), reverse=True
    )
    kept: list[int] = []
    for idx in by_score:
        coord = raw_boxes[idx]["coordinate"]
        if any(_box_iou(coord, raw_boxes[prev]["coordinate"]) >= iou_threshold for prev in kept):
            continue
        kept.append(idx)
    kept.sort()
    return [raw_boxes[idx] for idx in kept]


def decode_doclayout_v4_outputs(
    *,
    logits: np.ndarray,
    pred_boxes: np.ndarray,
    relative_order_logits: np.ndarray,
    successor_order_logits: np.ndarray,
    target_sizes: list[tuple[int, int]],
    id2label: dict[int, str],
    threshold: float = DEFAULT_THRESHOLD,
) -> list[list[LayoutRegion]]:
    """Decode PP-DocLayoutV4 tensors into reading-ordered ``LayoutRegion`` lists with quads."""
    batch_size, num_queries, num_classes = logits.shape
    if len(target_sizes) != batch_size:
        raise ValueError("target_sizes length must match batch dimension of logits")
    probs = _sigmoid(logits).reshape(batch_size, num_queries * num_classes)
    results: list[list[LayoutRegion]] = []

    for b in range(batch_size):
        img_h, img_w = target_sizes[b]
        row_probs = probs[b]
        k = min(num_queries, row_probs.size)
        top_flat = np.argpartition(row_probs, -k)[-k:]
        top_flat = top_flat[np.argsort(row_probs[top_flat])[::-1]]
        top_scores = row_probs[top_flat]
        keep = top_scores >= threshold
        if not np.any(keep):
            results.append([])
            continue

        top_flat = top_flat[keep]
        top_scores = top_scores[keep]
        class_ids = top_flat % num_classes
        query_ids = top_flat // num_classes

        quads_px, boxes_px = decode_v4_quad_boxes(pred_boxes[b, query_ids], img_w, img_h)
        rel_sub = relative_order_logits[b][np.ix_(query_ids, query_ids)]
        succ_sub = successor_order_logits[b][np.ix_(query_ids, query_ids)]
        ranks = decode_v4_reading_order(rel_sub, succ_sub)
        sort_idx = np.argsort(ranks, kind="stable")

        raw_boxes: list[dict[str, Any]] = []
        for pos, idx in enumerate(sort_idx):
            x0, y0, x1, y1 = (float(v) for v in boxes_px[idx])
            if x1 <= x0 or y1 <= y0:
                continue
            raw_label = id2label.get(int(class_ids[idx]), "text")
            quad = tuple((float(pt[0]), float(pt[1])) for pt in quads_px[idx])
            raw_boxes.append(
                {
                    "label": raw_label,
                    "coordinate": [x0, y0, x1, y1],
                    "score": float(top_scores[idx]),
                    "order": pos + 1,
                    "quad_points": quad,
                }
            )

        raw_boxes = _dedupe_overlapping_raw_boxes(raw_boxes)
        try:
            ordered = constrain_detector_order(raw_boxes)
        except ValueError:
            ordered = raw_boxes

        regions: list[LayoutRegion] = []
        for idx, item in enumerate(ordered):
            x0, y0, x1, y1 = item["coordinate"]
            raw_label = str(item["label"])
            regions.append(
                LayoutRegion(
                    index=idx,
                    raw_label=raw_label,
                    label=canonicalize_label(raw_label),
                    score=float(item["score"]),
                    bbox_pixels=(float(x0), float(y0), float(x1), float(y1)),
                    order=int(item.get("order") or (idx + 1)),
                    quad_points=item.get("quad_points"),
                )
            )
        results.append(regions)
    return results


def decode_paddle_v4_detection_outputs(
    *,
    boxes_tensor: np.ndarray,
    counts: np.ndarray,
    query_indices: np.ndarray,
    relative_order_logits: np.ndarray,
    successor_order_logits: np.ndarray,
    target_sizes: list[tuple[int, int]],
    id2label: dict[int, str],
    threshold: float = DEFAULT_THRESHOLD,
) -> list[list[LayoutRegion]]:
    """Decode PaddlePaddle PP-DocLayoutV4 ONNX ``(N, 10)`` quad + S2R reading-order outputs."""
    results: list[list[LayoutRegion]] = []
    offset = 0
    for b, (img_h, img_w) in enumerate(target_sizes):
        count = int(counts[b]) if b < len(counts) else 0
        rows = boxes_tensor[offset : offset + count]
        offset += count
        if rows.size == 0:
            results.append([])
            continue

        keep_idx = np.where(rows[:, 1] >= threshold)[0]
        if keep_idx.size == 0:
            results.append([])
            continue

        kept = rows[keep_idx]
        q_row = np.asarray(query_indices[b], dtype=np.int64)
        max_q = int(relative_order_logits.shape[1])
        orig_q = q_row[keep_idx] if keep_idx.max() < q_row.shape[0] else keep_idx
        if np.all((orig_q >= 0) & (orig_q < max_q)):
            rel_sub = relative_order_logits[b][np.ix_(orig_q, orig_q)]
            succ_sub = successor_order_logits[b][np.ix_(orig_q, orig_q)]
            ranks = decode_v4_reading_order(rel_sub, succ_sub)
            sort_idx = np.argsort(ranks, kind="stable")
        else:
            sort_idx = np.arange(len(kept))

        raw_boxes: list[dict[str, Any]] = []
        for pos, idx in enumerate(sort_idx):
            row = kept[idx]
            class_id = int(row[0])
            score = float(row[1])
            pts = np.asarray(row[2:10], dtype=np.float32).reshape(4, 2)
            pts[:, 0] = np.clip(pts[:, 0], 0.0, float(img_w))
            pts[:, 1] = np.clip(pts[:, 1], 0.0, float(img_h))
            x0 = float(pts[:, 0].min())
            y0 = float(pts[:, 1].min())
            x1 = float(pts[:, 0].max())
            y1 = float(pts[:, 1].max())
            if x1 <= x0 or y1 <= y0:
                continue
            raw_label = id2label.get(class_id, "text")
            quad = tuple((float(pt[0]), float(pt[1])) for pt in pts)
            raw_boxes.append(
                {
                    "label": raw_label,
                    "coordinate": [x0, y0, x1, y1],
                    "score": score,
                    "order": pos + 1,
                    "quad_points": quad,
                }
            )

        raw_boxes = _dedupe_overlapping_raw_boxes(raw_boxes)
        try:
            ordered = constrain_detector_order(raw_boxes)
        except ValueError:
            ordered = raw_boxes

        regions: list[LayoutRegion] = []
        for idx, item in enumerate(ordered):
            x0, y0, x1, y1 = item["coordinate"]
            raw_label = str(item["label"])
            regions.append(
                LayoutRegion(
                    index=idx,
                    raw_label=raw_label,
                    label=canonicalize_label(raw_label),
                    score=float(item["score"]),
                    bbox_pixels=(float(x0), float(y0), float(x1), float(y1)),
                    order=int(item.get("order") or (idx + 1)),
                    quad_points=item.get("quad_points"),
                )
            )
        results.append(regions)
    return results


def _parse_warp_params(raw_warp: Any, batch_size: int) -> list[WarpParams | None]:
    warps: list[WarpParams | None] = [None] * batch_size
    if raw_warp is None:
        return warps
    arr = np.asarray(raw_warp, dtype=np.float32)
    if arr.ndim < 2 or arr.shape[1] < 5:
        return warps
    for b in range(min(batch_size, arr.shape[0])):
        row = arr[b]
        warps[b] = WarpParams(
            roll_deg=float(row[0]),
            roll_quadrant_conf=float(row[1]),
            shear_deg=float(row[2]),
            kx=float(row[3]),
            ky=float(row[4]),
        )
    return warps


def _find_onnx_file(model_dir: Path) -> Path:
    for candidate in (
        "PP-DocLayoutV4-int8-v2.onnx",
        "PP-DocLayoutV4.onnx",
        "inference.onnx",
        "model.onnx",
    ):
        path = model_dir / candidate
        if path.is_file():
            return path
    found = sorted(model_dir.glob("*.onnx"))
    if found:
        return found[0]
    raise FileNotFoundError(f"No PP-DocLayout ONNX file found in {model_dir}")


class _TensorMeta:
    def __init__(self, name: str, shape: list[Any]) -> None:
        self.name = name
        self.shape = shape


class _OpenVINOLayoutSession:
    """Thin OpenVINO CPU session shim with ORT-compatible ``run()`` interface."""

    def __init__(
        self,
        onnx_path: Path,
        *,
        num_threads: int = 0,
        precision: str = "fp32",
    ) -> None:
        from openvino import Core

        core = Core()
        config: dict[str, str] = {"PERFORMANCE_HINT": "LATENCY"}
        if num_threads > 0:
            config["INFERENCE_NUM_THREADS"] = str(num_threads)
        supported = set(core.get_property("CPU", "SUPPORTED_PROPERTIES"))
        if "INFERENCE_PRECISION_HINT" in supported:
            config["INFERENCE_PRECISION_HINT"] = "bf16" if precision == "bf16" else "f32"
        model = core.read_model(str(onnx_path))
        self._compiled = core.compile_model(model, "CPU", config)
        self._request = self._compiled.create_infer_request()
        self._inputs = [
            _TensorMeta(
                inp.get_any_name(),
                [dim.get_length() if dim.is_static else None for dim in inp.get_partial_shape()],
            )
            for inp in self._compiled.inputs
        ]
        self._outputs = [_TensorMeta(out.get_any_name(), []) for out in self._compiled.outputs]

    def get_inputs(self) -> list[_TensorMeta]:
        return self._inputs

    def get_outputs(self) -> list[_TensorMeta]:
        return self._outputs

    def run(self, output_names: list[str], feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        self._request.infer(inputs=feeds)
        return [self._request.get_output_tensor(i).data.copy() for i in range(len(self._outputs))]


def _resolve_providers(device: str) -> list[str]:
    if device == "cuda":
        import onnxruntime as ort

        available = ort.get_available_providers()
        if "CUDAExecutionProvider" in available:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


class OnnxLayoutDetector:
    """Thread-safe pure-NumPy ONNXRuntime/OpenVINO PP-DocLayoutV4 layout detector."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        device: str = "cpu",
        ort_threads: int = 0,
        threshold: float = DEFAULT_THRESHOLD,
        ocr_runtime: str = "onnxruntime",
        ocr_precision: str = "fp32",
        session: Any | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.device = device
        self.threshold = threshold
        (
            self.id2label,
            self.input_size,
            self.rescale_factor,
            self.mean,
            self.std,
        ) = _load_config(self.model_dir)

        if session is not None:
            self.session = session
        else:
            onnx_path = _find_onnx_file(self.model_dir)
            use_ov = False
            if device != "cuda" and ocr_runtime in ("auto", "openvino"):
                import importlib.util

                use_ov = importlib.util.find_spec("openvino") is not None
            if use_ov:
                try:
                    self.session = _OpenVINOLayoutSession(
                        onnx_path,
                        num_threads=ort_threads,
                        precision=ocr_precision,
                    )
                except Exception:
                    if ocr_runtime == "openvino":
                        raise
                    use_ov = False
            if not use_ov:
                import onnxruntime as ort

                options = ort.SessionOptions()
                options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                options.inter_op_num_threads = 1
                options.log_severity_level = 3
                if ort_threads > 0:
                    options.intra_op_num_threads = ort_threads
                self.session = ort.InferenceSession(
                    str(onnx_path),
                    sess_options=options,
                    providers=_resolve_providers(device),
                )

        inputs = list(self.session.get_inputs())
        self.input_names = [inp.name for inp in inputs]
        self.input_name = self.input_names[0]
        self.output_names = [out.name for out in self.session.get_outputs()]
        self._is_paddle_export = (
            "im_shape" in self.input_names
            and "image" in self.input_names
            and "scale_factor" in self.input_names
        )
        self._is_v4_export = (
            "relative_order_logits" in self.output_names
            and "successor_order_logits" in self.output_names
        )
        primary_shape = getattr(inputs[0], "shape", None) if inputs else None
        self._static_batch_one = (
            not self._is_paddle_export
            and isinstance(primary_shape, (list, tuple))
            and len(primary_shape) >= 1
            and isinstance(primary_shape[0], int)
            and primary_shape[0] == 1
        )

    def detect_batch_with_warp(
        self, images: list[np.ndarray]
    ) -> tuple[list[list[LayoutRegion]], list[WarpParams | None]]:
        """Run layout detection across a batch, returning per-page regions and V4 warp params."""
        if not images:
            return [], []
        if self._static_batch_one and len(images) > 1:
            all_regions: list[list[LayoutRegion]] = []
            all_warps: list[WarpParams | None] = []
            for img in images:
                regs, warps = self.detect_batch_with_warp([img])
                all_regions.extend(regs)
                all_warps.extend(warps)
            return all_regions, all_warps
        target_sizes = [(int(img.shape[0]), int(img.shape[1])) for img in images]
        pixel_values = preprocess_rgb_batch(
            images,
            input_size=self.input_size,
            rescale_factor=self.rescale_factor,
            mean=self.mean,
            std=self.std,
        )
        if self._is_paddle_export:
            target_h, target_w = self.input_size
            im_shape = np.array(
                [[float(target_h), float(target_w)] for _ in target_sizes],
                dtype=np.float32,
            )
            scale_factor = np.array(
                [
                    [float(target_h) / max(1, h), float(target_w) / max(1, w)]
                    for h, w in target_sizes
                ],
                dtype=np.float32,
            )
            raw_outputs = self.session.run(
                self.output_names,
                {
                    "im_shape": im_shape,
                    "image": pixel_values,
                    "scale_factor": scale_factor,
                },
            )
            boxes_tensor = np.asarray(raw_outputs[0])
            counts = np.asarray(raw_outputs[1])
            if len(raw_outputs) < 5 or boxes_tensor.ndim != 2 or boxes_tensor.shape[1] < 10:
                raise ValueError(
                    "Expected Paddle PP-DocLayoutV4 ONNX outputs with (N, 10) quad rows and S2R order tensors"
                )
            regions = decode_paddle_v4_detection_outputs(
                boxes_tensor=boxes_tensor,
                counts=counts,
                query_indices=np.asarray(raw_outputs[2]),
                relative_order_logits=np.asarray(raw_outputs[3]),
                successor_order_logits=np.asarray(raw_outputs[4]),
                target_sizes=target_sizes,
                id2label=self.id2label,
                threshold=self.threshold,
            )
            raw_warp = raw_outputs[5] if len(raw_outputs) >= 6 else None
            return regions, _parse_warp_params(raw_warp, len(images))

        raw_outputs = self.session.run(self.output_names, {self.input_name: pixel_values})
        by_name = dict(zip(self.output_names, raw_outputs))

        logits = np.asarray(by_name.get("logits", raw_outputs[0]))
        pred_boxes = np.asarray(by_name.get("pred_boxes", raw_outputs[1]))
        rel_logits = np.asarray(by_name["relative_order_logits"])
        succ_logits = np.asarray(by_name["successor_order_logits"])
        regions = decode_doclayout_v4_outputs(
            logits=logits,
            pred_boxes=pred_boxes,
            relative_order_logits=rel_logits,
            successor_order_logits=succ_logits,
            target_sizes=target_sizes,
            id2label=self.id2label,
            threshold=self.threshold,
        )
        warps = _parse_warp_params(by_name.get("warp_params"), len(images))
        return regions, warps

    def detect_batch(self, images: list[np.ndarray]) -> list[list[LayoutRegion]]:
        """Run layout detection across a batch of RGB uint8 page arrays."""
        regions, _ = self.detect_batch_with_warp(images)
        return regions

    def detect_with_warp(self, rgb: np.ndarray) -> tuple[list[LayoutRegion], WarpParams | None]:
        """Run layout detection on a single RGB uint8 page array with optional warp params."""
        regions, warps = self.detect_batch_with_warp([rgb])
        return regions[0], warps[0]

    def detect(self, rgb: np.ndarray) -> list[LayoutRegion]:
        """Run layout detection on a single RGB uint8 page array."""
        return self.detect_batch([rgb])[0]

    def close(self) -> None:
        self.session = None
