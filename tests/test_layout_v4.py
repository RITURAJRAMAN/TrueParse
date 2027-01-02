"""Phase 1 tests for PP-DocLayoutV4 INT8 ONNX decoding, S2R+Kahn order, rectification, and pool."""

# ruff: noqa: E402

from __future__ import annotations

import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

from trueparse.backends.layout_onnx import (
    DEFAULT_ID2LABEL,
    OnnxLayoutDetector,
    WarpParams,
    decode_doclayout_v4_outputs,
    decode_paddle_v4_detection_outputs,
    decode_v4_quad_boxes,
    decode_v4_reading_order,
    preprocess_rgb_batch,
    rectify_page_rgb,
)
from trueparse.backends.ocr_codec import build_ocr_document
from trueparse.backends.onnx_ocr import OnnxOCREngine, compute_thread_budget
from trueparse.backends.recognizer import OCRBlock, OCRPageResult, PageImage


class _FakeTensorInfo:
    def __init__(self, name: str):
        self.name = name


def test_preprocess_rgb_direct_resize_no_letterboxing():
    # Non-square image with distinct edge markers; direct resize fills entire 800x800 frame.
    img = np.zeros((400, 1000, 3), dtype=np.uint8)
    img[:, :, 0] = 255  # pure red across entire width and height
    batch = preprocess_rgb_batch([img], input_size=(800, 800))
    assert batch.shape == (1, 3, 800, 800)
    assert batch.dtype == np.float32
    assert np.allclose(batch[0, 0], 1.0, atol=1e-4)
    assert np.allclose(batch[0, 1], 0.0, atol=1e-4)
    assert np.allclose(batch[0, 2], 0.0, atol=1e-4)


def test_decode_v4_quad_boxes_and_optional_payload_field():
    # cx=0.5, cy=0.5 with symmetric corners around 0.5 -> [0.3,0.4]..[0.7,0.6] normalized.
    pred = np.array(
        [[0.5, 0.5, 0.3, 0.4, 0.7, 0.4, 0.7, 0.6, 0.3, 0.6]],
        dtype=np.float32,
    )
    quads, boxes = decode_v4_quad_boxes(pred, img_w=1000, img_h=500)
    assert quads.shape == (1, 4, 2)
    assert boxes.shape == (1, 4)
    assert boxes[0].tolist() == pytest.approx([300.0, 200.0, 700.0, 300.0])
    assert quads[0, 0].tolist() == pytest.approx([300.0, 200.0])
    assert quads[0, 2].tolist() == pytest.approx([700.0, 300.0])

    # Verify optional quad_points round-trips cleanly inside trueparse_ocr_v1 payload.
    page_img = PageImage(1, 0, 500.0, 250.0, 0, 2.0, np.zeros((500, 1000, 3), dtype=np.uint8))
    quad_tuple = tuple((float(p[0]), float(p[1])) for p in quads[0])
    doc = build_ocr_document(
        source_sha256=hashlib.sha256(b"%PDF-1.4").hexdigest(),
        page_count=1,
        page_images=[page_img],
        page_results=[
            OCRPageResult(
                page_number=1,
                blocks=[
                    OCRBlock(
                        id="p1_b0",
                        index=0,
                        label="text",
                        bbox_pixels=(300.0, 200.0, 700.0, 300.0),
                        bbox_points=(150.0, 100.0, 350.0, 150.0),
                        confidence=0.95,
                        content_markdown="Hello",
                        content_text="Hello",
                        quad_points=quad_tuple,
                    )
                ],
                engine_name="onnx_ppocrv6",
            )
        ],
        engine_name="onnx_ppocrv6",
    )
    payload = json.loads(doc.model_dump_json())["provider_document"]["pages"][0]["blocks"][0]
    flat = [coord for pt in payload["quad_points"] for coord in pt]
    assert flat == pytest.approx([300.0, 200.0, 700.0, 200.0, 700.0, 300.0, 300.0, 300.0])


def test_decode_v4_reading_order_s2r_kahn_and_cycle_breaking():
    # Chain 2 -> 0 -> 1 via successor logits, with a weak cycle edge 1 -> 2 that must be dropped.
    succ = np.array(
        [
            [-1e4, 5.0, -5.0],
            [-5.0, -1e4, 0.5],  # weak cycle back-edge
            [5.0, -5.0, -1e4],
        ],
        dtype=np.float32,
    )
    # Relative order agrees: 2 before 0, 0 before 1, 2 before 1.
    rel = np.array(
        [
            [0.0, 4.0, -4.0],
            [-4.0, 0.0, -4.0],
            [4.0, 4.0, 0.0],
        ],
        dtype=np.float32,
    )
    ranks = decode_v4_reading_order(rel, succ)
    # Node 2 has rank 0, node 0 has rank 1, node 1 has rank 2.
    assert ranks.tolist() == [1, 2, 0]


def test_decode_v4_outputs_and_detector_warp(tmp_path):
    logits = np.full((1, 3, 25), -10.0, dtype=np.float32)
    logits[0, 0, 22] = 4.0  # text
    logits[0, 1, 6] = 4.0  # doc_title
    logits[0, 2, 21] = 4.0  # table
    pred_boxes = np.array(
        [
            [
                [0.5, 0.3, 0.2, 0.4, 0.8, 0.4, 0.8, 0.6, 0.2, 0.6],
                [0.5, 0.1, 0.2, 0.45, 0.8, 0.45, 0.8, 0.55, 0.2, 0.55],
                [0.5, 0.7, 0.1, 0.35, 0.9, 0.35, 0.9, 0.65, 0.1, 0.65],
            ]
        ],
        dtype=np.float32,
    )
    succ = np.array(
        [
            [
                [-1e4, -5.0, 5.0],
                [5.0, -1e4, -5.0],
                [-5.0, -5.0, -1e4],
            ]
        ],
        dtype=np.float32,
    )
    rel = np.array(
        [
            [
                [0.0, -5.0, 5.0],
                [5.0, 0.0, 5.0],
                [-5.0, -5.0, 0.0],
            ]
        ],
        dtype=np.float32,
    )
    warp = np.array([[90.2, 0.999, 0.1, 0.0, 0.0]], dtype=np.float32)

    class _FakeV4Session:
        def get_inputs(self):
            return [_FakeTensorInfo("pixel_values")]

        def get_outputs(self):
            return [
                _FakeTensorInfo("logits"),
                _FakeTensorInfo("pred_boxes"),
                _FakeTensorInfo("relative_order_logits"),
                _FakeTensorInfo("successor_order_logits"),
                _FakeTensorInfo("warp_params"),
            ]

        def run(self, names, feed):
            assert feed["pixel_values"].shape == (1, 3, 800, 800)
            return [logits, pred_boxes, rel, succ, warp]

    det = OnnxLayoutDetector(tmp_path, session=_FakeV4Session())
    regions, wp = det.detect_with_warp(np.zeros((1000, 800, 3), dtype=np.uint8))
    assert [r.label for r in regions] == ["title", "text", "table"]
    assert all(r.quad_points is not None and len(r.quad_points) == 4 for r in regions)
    assert wp is not None and wp.roll_deg == pytest.approx(90.2)
    assert wp.roll_quadrant_conf == pytest.approx(0.999)

    direct = decode_doclayout_v4_outputs(
        logits=logits,
        pred_boxes=pred_boxes,
        relative_order_logits=rel,
        successor_order_logits=succ,
        target_sizes=[(1000, 800)],
        id2label=DEFAULT_ID2LABEL,
    )[0]
    assert [r.label for r in direct] == ["title", "text", "table"]


def test_rectify_page_rgb_quarter_turns_and_deskew():
    img = np.zeros((120, 80, 3), dtype=np.uint8)
    # 0 deg / low confidence -> untouched
    out, cw, res = rectify_page_rgb(img, WarpParams(roll_deg=90.0, roll_quadrant_conf=0.5))
    assert cw == 0 and res == 0.0 and out.shape == (120, 80, 3)

    # +90 CCW -> rotated CW (270) to upright, swaps H/W.
    out90, cw90, res90 = rectify_page_rgb(img, WarpParams(roll_deg=90.1, roll_quadrant_conf=0.99))
    assert cw90 == 270 and res90 == 0.0 and out90.shape == (80, 120, 3)

    # -90 (270 CCW) -> rotated CCW (90) to upright, swaps H/W.
    out270, cw270, res270 = rectify_page_rgb(
        img, WarpParams(roll_deg=-89.6, roll_quadrant_conf=0.99)
    )
    assert cw270 == 90 and res270 == 0.0 and out270.shape == (80, 120, 3)

    # 180 deg
    out180, cw180, res180 = rectify_page_rgb(
        img, WarpParams(roll_deg=179.7, roll_quadrant_conf=0.99)
    )
    assert cw180 == 180 and res180 == 0.0 and out180.shape == (120, 80, 3)

    # Small skew (+5.0 deg CCW) triggers residual deskew.
    out5, cw5, res5 = rectify_page_rgb(img, WarpParams(roll_deg=5.0, roll_quadrant_conf=0.99))
    assert cw5 == 0 and res5 == pytest.approx(5.0) and out5.shape == (120, 80, 3)

    # Tiny jitter (<1.5 deg) ignored.
    _, cw0, res0 = rectify_page_rgb(img, WarpParams(roll_deg=0.4, roll_quadrant_conf=0.99))
    assert cw0 == 0 and res0 == 0.0


def test_thread_budget_physical_cores_and_zero_torch(tmp_path):
    w1, t1 = compute_thread_budget(1, ocr_workers=0)
    assert w1 == 1 and 1 <= t1 <= 8
    w4, t4 = compute_thread_budget(4, ocr_workers=0)
    assert w4 == 1 and 1 <= t4 <= 8
    w_explicit, t_explicit = compute_thread_budget(4, ocr_workers=2)
    assert w_explicit == 2 and t_explicit >= 1

    # Verify OnnxOCREngine triggers single re-detect after V4 rectification.
    calls = []

    class _FakeV4Layout:
        def detect_with_warp(self, rgb):
            calls.append(("warp", rgb.shape))
            return [], WarpParams(roll_deg=90.0, roll_quadrant_conf=0.99)

        def detect(self, rgb):
            calls.append(("detect", rgb.shape))
            return []

        def close(self):
            pass

    class _EmptyOCR:
        def __call__(self, img):
            return SimpleNamespace(boxes=[], txts=[], scores=[])

    page = PageImage(1, 0, 100.0, 200.0, 0, 1.0, np.full((200, 100, 3), 240, dtype=np.uint8))
    page.rgb[50:60, 20:80] = 0
    eng = OnnxOCREngine(
        layout_model_dir=tmp_path,
        layout_detector=_FakeV4Layout(),
        ocr_engine=_EmptyOCR(),
        ocr_rectify=True,
    )
    eng.parse_pages([page])
    assert calls == [("warp", (200, 100, 3)), ("detect", (100, 200, 3))]

    assert "torch" not in sys.modules
    assert "transformers" not in sys.modules


def test_paddle_v4_fp32_quad_and_query_index_decoding(tmp_path):
    # Mimic PaddlePaddle/PP-DocLayoutV4_onnx inference.onnx outputs:
    # row 0 = bottom text (mapped to query index 1), row 1 = top title (mapped to query index 0).
    boxes = np.array(
        [
            [22.0, 0.95, 100.0, 500.0, 400.0, 500.0, 400.0, 540.0, 100.0, 540.0],
            [6.0, 0.92, 100.0, 100.0, 350.0, 100.0, 350.0, 140.0, 100.0, 140.0],
            [22.0, 0.10, 0.0, 0.0, 10.0, 0.0, 10.0, 10.0, 0.0, 10.0],
        ],
        dtype=np.float32,
    )
    counts = np.array([3], dtype=np.int32)
    query_indices = np.array([[1, 0, 2]], dtype=np.int64)
    rel = np.zeros((1, 3, 3), dtype=np.float32)
    succ = np.full((1, 3, 3), -10.0, dtype=np.float32)
    # In original query space, q0 (top title) precedes q1 (bottom text).
    rel[0, 0, 1] = 8.0
    rel[0, 1, 0] = -8.0
    succ[0, 0, 1] = 8.0

    regions = decode_paddle_v4_detection_outputs(
        boxes_tensor=boxes,
        counts=counts,
        query_indices=query_indices,
        relative_order_logits=rel,
        successor_order_logits=succ,
        target_sizes=[(800, 600)],
        id2label=DEFAULT_ID2LABEL,
        threshold=0.5,
    )[0]
    assert len(regions) == 2
    assert regions[0].raw_label == "doc_title"
    assert regions[0].bbox_pixels == pytest.approx((100.0, 100.0, 350.0, 140.0))
    assert regions[0].quad_points is not None and len(regions[0].quad_points) == 4
    assert regions[1].raw_label == "text"
    assert regions[1].bbox_pixels == pytest.approx((100.0, 500.0, 400.0, 540.0))

    class _FakePaddleV4Session:
        def get_inputs(self):
            return [
                _FakeTensorInfo("im_shape"),
                _FakeTensorInfo("image"),
                _FakeTensorInfo("scale_factor"),
            ]

        def get_outputs(self):
            return [_FakeTensorInfo(f"fetch_name_{i}") for i in range(6)]

        def run(self, output_names, feeds):
            assert feeds["im_shape"].tolist() == [[800.0, 800.0]]
            warp = np.array([[5.0, 0.99, 0.1, 0.0, 0.0]], dtype=np.float32)
            return [boxes, counts, query_indices, rel, succ, warp]

    det = OnnxLayoutDetector(tmp_path, session=_FakePaddleV4Session())
    regs, warps = det.detect_batch_with_warp([np.zeros((800, 600, 3), dtype=np.uint8)])
    assert [r.raw_label for r in regs[0]] == ["doc_title", "text"]
    assert warps[0] is not None and warps[0].roll_deg == pytest.approx(5.0)


def test_dedupe_overlapping_boxes_and_static_batch_one(tmp_path):
    from trueparse.backends.layout_onnx import _dedupe_overlapping_raw_boxes

    # Exact duplicate (IoU=1.0) keeps higher score; nested box (low IoU) is preserved.
    raw = [
        {"label": "paragraph_title", "coordinate": [120, 221, 522, 280], "score": 0.70, "order": 1},
        {"label": "header", "coordinate": [120, 221, 522, 280], "score": 0.51, "order": 2},
        {"label": "table", "coordinate": [50, 300, 550, 700], "score": 0.95, "order": 3},
        {"label": "text", "coordinate": [60, 320, 200, 350], "score": 0.90, "order": 4},
    ]
    deduped = _dedupe_overlapping_raw_boxes(raw)
    assert [(r["label"], r["score"]) for r in deduped] == [
        ("paragraph_title", 0.70),
        ("table", 0.95),
        ("text", 0.90),
    ]

    seen_batches = []

    class _StaticBatchOneSession:
        def get_inputs(self):
            info = _FakeTensorInfo("pixel_values")
            info.shape = [1, 3, 800, 800]
            return [info]

        def get_outputs(self):
            return [
                _FakeTensorInfo("logits"),
                _FakeTensorInfo("pred_boxes"),
                _FakeTensorInfo("relative_order_logits"),
                _FakeTensorInfo("successor_order_logits"),
                _FakeTensorInfo("warp_params"),
            ]

        def run(self, output_names, feeds):
            b = feeds["pixel_values"].shape[0]
            assert b == 1
            seen_batches.append(b)
            return [
                np.full((1, 2, 25), -10.0, dtype=np.float32),
                np.zeros((1, 2, 10), dtype=np.float32),
                np.zeros((1, 2, 2), dtype=np.float32),
                np.full((1, 2, 2), -10.0, dtype=np.float32),
                np.array([[0.0, 0.99, 0.0, 0.0, 0.0]], dtype=np.float32),
            ]

    det = OnnxLayoutDetector(tmp_path, session=_StaticBatchOneSession())
    imgs = [np.zeros((200, 100, 3), dtype=np.uint8), np.zeros((200, 100, 3), dtype=np.uint8)]
    regs, warps = det.detect_batch_with_warp(imgs)
    assert seen_batches == [1, 1]
    assert len(regs) == 2 and len(warps) == 2
