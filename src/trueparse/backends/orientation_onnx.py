"""Pure ONNX Runtime document orientation classifier (PP-LCNet_x1_0_doc_ori).

Classifies a page image as 0, 90, 180, or 270 degrees clockwise from upright and
rotates it back to upright before layout detection and OCR. Zero PyTorch/Paddle imports.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

ORIENTATION_LABELS: tuple[int, ...] = (0, 90, 180, 270)
DEFAULT_MIN_CONFIDENCE = 0.6
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_orientation_rgb(rgb: np.ndarray) -> np.ndarray:
    """Resize short side to 256, center-crop 224x224, normalize, return ``(1, 3, 224, 224)``."""
    import cv2

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H, W, 3), got shape {rgb.shape}")
    height, width = rgb.shape[:2]
    scale = 256.0 / max(1, min(height, width))
    new_h = max(224, int(round(height * scale)))
    new_w = max(224, int(round(width * scale)))
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    y0 = max(0, (new_h - 224) // 2)
    x0 = max(0, (new_w - 224) // 2)
    crop = resized[y0 : y0 + 224, x0 : x0 + 224].astype(np.float32) * np.float32(1.0 / 255.0)
    normed = (crop - _IMAGENET_MEAN) / _IMAGENET_STD
    return np.ascontiguousarray(np.transpose(normed, (2, 0, 1))[np.newaxis, ...])


def rotate_upright(rgb: np.ndarray, detected_cw_angle: int) -> np.ndarray:
    """Undo a detected clockwise rotation (90, 180, or 270 degrees)."""
    import cv2

    if detected_cw_angle == 90:
        return np.ascontiguousarray(cv2.rotate(rgb, cv2.ROTATE_90_COUNTERCLOCKWISE))
    if detected_cw_angle == 180:
        return np.ascontiguousarray(cv2.rotate(rgb, cv2.ROTATE_180))
    if detected_cw_angle == 270:
        return np.ascontiguousarray(cv2.rotate(rgb, cv2.ROTATE_90_CLOCKWISE))
    return rgb


def _find_onnx_file(model_dir: Path) -> Path:
    for candidate in ("inference.onnx", "model.onnx"):
        path = model_dir / candidate
        if path.is_file():
            return path
    found = sorted(model_dir.glob("*.onnx"))
    if found:
        return found[0]
    raise FileNotFoundError(f"No orientation ONNX file found in {model_dir}")


def _resolve_providers(device: str) -> list[str]:
    if device == "cuda":
        import onnxruntime as ort

        if "CUDAExecutionProvider" in ort.get_available_providers():
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


class OnnxOrientationClassifier:
    """Pure-ONNX 4-way page orientation classifier (0/90/180/270)."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        device: str = "cpu",
        ort_threads: int = 0,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        session: Any | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.min_confidence = min_confidence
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
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def predict_angle(self, rgb: np.ndarray) -> tuple[int, float]:
        """Return ``(clockwise_angle, confidence)``."""
        blob = preprocess_orientation_rgb(rgb)
        probs = np.asarray(self.session.run([self.output_name], {self.input_name: blob})[0])[0]
        idx = int(np.argmax(probs))
        return ORIENTATION_LABELS[idx], float(probs[idx])

    def orient_upright(self, rgb: np.ndarray) -> tuple[np.ndarray, int]:
        """Return ``(upright_rgb, corrected_cw_angle)``."""
        angle, confidence = self.predict_angle(rgb)
        if angle != 0 and confidence >= self.min_confidence:
            return rotate_upright(rgb, angle), angle
        return rgb, 0

    def close(self) -> None:
        self.session = None
