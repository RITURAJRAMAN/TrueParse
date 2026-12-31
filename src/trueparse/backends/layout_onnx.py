"""Pure ONNX Runtime wrapper for PP-DocLayoutV3 (zero PyTorch, zero PaddlePaddle)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .reading_order import constrain_detector_order

DEFAULT_INPUT_SIZE = (800, 800)  # (height, width)
DEFAULT_THRESHOLD = 0.5

# Official PP-DocLayoutV3 25-class fallback mapping matching PaddlePaddle/PP-DocLayoutV3_safetensors.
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
    """Map a PP-DocLayoutV3 raw class name to TrueParse's canonical region category."""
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


def _compute_order_seqs(order_logits: np.ndarray) -> np.ndarray:
    """Compute reading-order ranks from pairwise logits ``(B, Q, Q)``."""
    order_scores = _sigmoid(order_logits)
    batch_size, seq_len, _ = order_scores.shape
    upper = np.triu(order_scores, k=1).sum(axis=1)
    lower = np.tril(1.0 - np.transpose(order_scores, (0, 2, 1)), k=-1).sum(axis=1)
    order_votes = upper + lower
    order_pointers = np.argsort(order_votes, axis=1, kind="stable")
    order_seq = np.empty_like(order_pointers)
    ranks = np.broadcast_to(np.arange(seq_len, dtype=order_pointers.dtype), (batch_size, seq_len))
    np.put_along_axis(order_seq, order_pointers, ranks, axis=1)
    return order_seq


def decode_doclayout_outputs(
    *,
    logits: np.ndarray,
    pred_boxes: np.ndarray,
    order_logits: np.ndarray | None,
    target_sizes: list[tuple[int, int]],
    id2label: dict[int, str],
    threshold: float = DEFAULT_THRESHOLD,
) -> list[list[LayoutRegion]]:
    """Decode PP-DocLayoutV3 raw ONNX tensors into reading-ordered ``LayoutRegion`` lists."""
    batch_size, num_queries, num_classes = logits.shape
    if len(target_sizes) != batch_size:
        raise ValueError("target_sizes length must match batch dimension of logits")

    # Convert normalized (cx, cy, w, h) -> normalized (x0, y0, x1, y1).
    cx = pred_boxes[..., 0:1]
    cy = pred_boxes[..., 1:2]
    bw = pred_boxes[..., 2:3]
    bh = pred_boxes[..., 3:4]
    xyxy = np.concatenate([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], axis=-1)

    probs = _sigmoid(logits).reshape(batch_size, num_queries * num_classes)
    order_seqs = (
        _compute_order_seqs(order_logits)
        if order_logits is not None
        else np.broadcast_to(np.arange(num_queries), (batch_size, num_queries))
    )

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
        ranks = order_seqs[b, query_ids]

        scale = np.array([img_w, img_h, img_w, img_h], dtype=np.float32)
        boxes_px = xyxy[b, query_ids] * scale
        boxes_px[:, [0, 2]] = np.clip(boxes_px[:, [0, 2]], 0.0, float(img_w))
        boxes_px[:, [1, 3]] = np.clip(boxes_px[:, [1, 3]], 0.0, float(img_h))

        sort_idx = np.argsort(ranks, kind="stable")
        raw_boxes: list[dict[str, Any]] = []
        for pos, idx in enumerate(sort_idx):
            x0, y0, x1, y1 = (float(v) for v in boxes_px[idx])
            if x1 <= x0 or y1 <= y0:
                continue
            raw_label = id2label.get(int(class_ids[idx]), "text")
            raw_boxes.append(
                {
                    "label": raw_label,
                    "coordinate": [x0, y0, x1, y1],
                    "score": float(top_scores[idx]),
                    "order": pos + 1,
                }
            )

        ordered = constrain_detector_order(raw_boxes)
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
                )
            )
        results.append(regions)
    return results


def decode_paddle_detection_outputs(
    *,
    boxes_tensor: np.ndarray,
    counts: np.ndarray,
    target_sizes: list[tuple[int, int]],
    id2label: dict[int, str],
    threshold: float = DEFAULT_THRESHOLD,
) -> list[list[LayoutRegion]]:
    """Decode PaddleDetection/PaddleX ONNX ``(N, 7)`` output rows."""
    results: list[list[LayoutRegion]] = []
    offset = 0
    for b, (img_h, img_w) in enumerate(target_sizes):
        count = int(counts[b]) if b < len(counts) else 0
        rows = boxes_tensor[offset : offset + count]
        offset += count
        if rows.size == 0:
            results.append([])
            continue

        keep = rows[:, 1] >= threshold
        kept = rows[keep]
        if kept.size == 0:
            results.append([])
            continue

        # Sort by predicted reading order (column 6) when present.
        if kept.shape[1] >= 7:
            kept = kept[np.argsort(kept[:, 6], kind="stable")]

        raw_boxes: list[dict[str, Any]] = []
        for pos, row in enumerate(kept):
            class_id = int(row[0])
            score = float(row[1])
            x0 = max(0.0, min(float(img_w), float(row[2])))
            y0 = max(0.0, min(float(img_h), float(row[3])))
            x1 = max(0.0, min(float(img_w), float(row[4])))
            y1 = max(0.0, min(float(img_h), float(row[5])))
            if x1 <= x0 or y1 <= y0:
                continue
            raw_label = id2label.get(class_id, "text")
            raw_boxes.append(
                {
                    "label": raw_label,
                    "coordinate": [x0, y0, x1, y1],
                    "score": score,
                    "order": pos + 1,
                }
            )

        ordered = constrain_detector_order(raw_boxes)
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
                )
            )
        results.append(regions)
    return results


def _find_onnx_file(model_dir: Path) -> Path:
    for candidate in ("PP-DocLayoutV3.onnx", "inference.onnx", "model.onnx"):
        path = model_dir / candidate
        if path.is_file():
            return path
    found = sorted(model_dir.glob("*.onnx"))
    if found:
        return found[0]
    raise FileNotFoundError(f"No PP-DocLayoutV3 ONNX file found in {model_dir}")


def _resolve_providers(device: str) -> list[str]:
    if device == "cuda":
        import onnxruntime as ort

        available = ort.get_available_providers()
        if "CUDAExecutionProvider" in available:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


class OnnxLayoutDetector:
    """Thread-safe pure-NumPy/ONNXRuntime PP-DocLayoutV3 layout detector."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        device: str = "cpu",
        ort_threads: int = 0,
        threshold: float = DEFAULT_THRESHOLD,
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
            import onnxruntime as ort

            onnx_path = _find_onnx_file(self.model_dir)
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

        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.input_name = self.input_names[0]
        self.output_names = [out.name for out in self.session.get_outputs()]
        self._is_paddle_export = (
            "im_shape" in self.input_names
            and "image" in self.input_names
            and "scale_factor" in self.input_names
        )

    def detect_batch(self, images: list[np.ndarray]) -> list[list[LayoutRegion]]:
        """Run layout detection across a batch of RGB uint8 page arrays."""
        if not images:
            return []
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
            return decode_paddle_detection_outputs(
                boxes_tensor=np.asarray(raw_outputs[0]),
                counts=np.asarray(raw_outputs[1]),
                target_sizes=target_sizes,
                id2label=self.id2label,
                threshold=self.threshold,
            )

        raw_outputs = self.session.run(self.output_names, {self.input_name: pixel_values})
        by_name = dict(zip(self.output_names, raw_outputs))

        logits = by_name.get("logits", raw_outputs[0])
        pred_boxes = by_name.get("pred_boxes", raw_outputs[1])
        order_logits = by_name.get("order_logits")
        if order_logits is None and len(raw_outputs) >= 4:
            order_logits = raw_outputs[3]

        return decode_doclayout_outputs(
            logits=np.asarray(logits),
            pred_boxes=np.asarray(pred_boxes),
            order_logits=np.asarray(order_logits) if order_logits is not None else None,
            target_sizes=target_sizes,
            id2label=self.id2label,
            threshold=self.threshold,
        )

    def detect(self, rgb: np.ndarray) -> list[LayoutRegion]:
        """Run layout detection on a single RGB uint8 page array."""
        return self.detect_batch([rgb])[0]

    def close(self) -> None:
        self.session = None
