"""Phase 1 tests for pure ONNX CPU OCR engine, layout decoding, and trueparse_ocr_v1 codec."""

# ruff: noqa: E402

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

from trueparse.backends.layout_onnx import (
    DEFAULT_ID2LABEL,
    OnnxLayoutDetector,
    canonicalize_label,
    decode_doclayout_outputs,
    decode_paddle_detection_outputs,
    preprocess_rgb_batch,
)
from trueparse.backends.ocr_codec import (
    build_ocr_document,
    html_table_to_markdown,
    html_table_to_text,
)
from trueparse.backends.onnx_ocr import OnnxOCREngine, compute_thread_budget
from trueparse.backends.recognizer import OCRBlock, OCRPageResult, PageImage
from trueparse.backends.statistics import table_count
from trueparse.config import ExportSpec
from trueparse.ir import SCHEMA_VERSION, Document
from trueparse.result import ParseResult


class _FakeTensorInfo:
    def __init__(self, name: str):
        self.name = name


class _FakeOnnxSession:
    def __init__(self, logits, pred_boxes, order_logits):
        self._logits = logits
        self._pred_boxes = pred_boxes
        self._order_logits = order_logits
        self.seen_inputs: list[np.ndarray] = []

    def get_inputs(self):
        return [_FakeTensorInfo("pixel_values")]

    def get_outputs(self):
        return [
            _FakeTensorInfo("logits"),
            _FakeTensorInfo("pred_boxes"),
            _FakeTensorInfo("out_masks"),
            _FakeTensorInfo("order_logits"),
        ]

    def run(self, output_names, feed_dict):
        arr = feed_dict["pixel_values"]
        self.seen_inputs.append(arr)
        b = arr.shape[0]
        masks = np.zeros((b, self._logits.shape[1], 4, 4), dtype=np.float32)
        return [self._logits, self._pred_boxes, masks, self._order_logits]


class _FakeRapidOCR:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[np.ndarray] = []

    def __call__(self, img):
        self.calls.append(img)
        if not self.responses:
            return SimpleNamespace(boxes=None, txts=None, scores=None)
        return self.responses.pop(0)


class _FakeTableEngine:
    def __init__(self, html: str):
        self.html = html
        self.calls: list[tuple[np.ndarray, object]] = []

    def __call__(self, img, ocr_results=None):
        self.calls.append((img, ocr_results))
        return SimpleNamespace(pred_html=self.html)


def _sample_page_image(page_number: int = 1, width: int = 400, height: int = 600) -> PageImage:
    rgb = np.full((height, width, 3), 255, dtype=np.uint8)
    # Mark non-blank content so uniform blank-page fast-skip does not trigger.
    rgb[10:20, 10:20] = 0
    return PageImage(
        page_number=page_number,
        page_index=page_number - 1,
        width_points=width / 2.0,
        height_points=height / 2.0,
        rotation=0,
        render_scale=2.0,
        rgb=rgb,
    )


def test_zero_torch_and_paddle_imports():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import trueparse.backends.onnx_ocr; "
                "assert 'torch' not in sys.modules, 'torch was imported'; "
                "assert 'paddle' not in sys.modules, 'paddle was imported'"
            ),
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr


def test_preprocess_rgb_batch_shape_and_range():
    rgb = np.full((120, 80, 3), 255, dtype=np.uint8)
    batch = preprocess_rgb_batch([rgb])
    assert batch.shape == (1, 3, 800, 800)
    assert batch.dtype == np.float32
    assert np.allclose(batch, 1.0)


def test_canonicalize_label_categories():
    assert canonicalize_label("doc_title") == "title"
    assert canonicalize_label("paragraph_title") == "title"
    assert canonicalize_label("table") == "table"
    assert canonicalize_label("image") == "figure"
    assert canonicalize_label("chart") == "chart"
    assert canonicalize_label("formula") == "formula"
    assert canonicalize_label("figure_title") == "caption"
    assert canonicalize_label("header") == "header"
    assert canonicalize_label("footer") == "footer"
    assert canonicalize_label("footnote") == "footnote"
    assert canonicalize_label("abstract") == "text"
    assert canonicalize_label("plain text") == "text"


def test_decode_doclayout_outputs_reading_order_and_scaling():
    num_queries, num_classes = 4, 25
    logits = np.full((1, num_queries, num_classes), -10.0, dtype=np.float32)
    # Query 0: bottom text block (y: 0.6..0.8)
    logits[0, 0, 22] = 5.0
    # Query 1: top doc_title (y: 0.05..0.15)
    logits[0, 1, 6] = 6.0
    # Query 2: table in middle (y: 0.25..0.55)
    logits[0, 2, 21] = 4.5
    # Query 3: below threshold noise
    logits[0, 3, 22] = -2.0

    pred_boxes = np.array(
        [
            [
                [0.5, 0.70, 0.8, 0.20],  # text bottom
                [0.5, 0.10, 0.8, 0.10],  # doc_title top
                [0.5, 0.40, 0.8, 0.30],  # table middle
                [0.5, 0.90, 0.5, 0.10],  # noise
            ]
        ],
        dtype=np.float32,
    )
    # Pairwise order logits: S[i, j] > 0 means query i precedes query j (anti-symmetric).
    # Desired reading order: query 1 (title) -> query 2 (table) -> query 0 (text).
    order_logits = np.zeros((1, num_queries, num_queries), dtype=np.float32)
    order_logits[0, 1, 2] = 5.0  # title before table
    order_logits[0, 2, 1] = -5.0
    order_logits[0, 2, 0] = 5.0  # table before text
    order_logits[0, 0, 2] = -5.0
    order_logits[0, 1, 0] = 5.0  # title before text
    order_logits[0, 0, 1] = -5.0

    regions = decode_doclayout_outputs(
        logits=logits,
        pred_boxes=pred_boxes,
        order_logits=order_logits,
        target_sizes=[(1000, 500)],
        id2label=DEFAULT_ID2LABEL,
        threshold=0.5,
    )[0]

    assert [r.label for r in regions] == ["title", "table", "text"]
    assert regions[0].raw_label == "doc_title"
    # Verify normalized box scaled to pixel coordinates (500x1000).
    assert regions[0].bbox_pixels == pytest.approx((50.0, 50.0, 450.0, 150.0))
    assert regions[1].bbox_pixels == pytest.approx((50.0, 250.0, 450.0, 550.0))


def test_onnx_ocr_routes_table_only_to_slanet_and_skips_figure(tmp_path):
    num_queries, num_classes = 3, 25
    logits = np.full((1, num_queries, num_classes), -10.0, dtype=np.float32)
    logits[0, 0, 6] = 6.0  # doc_title
    logits[0, 1, 21] = 6.0  # table
    logits[0, 2, 14] = 6.0  # image / figure
    pred_boxes = np.array(
        [
            [
                [0.5, 0.10, 0.8, 0.10],
                [0.5, 0.40, 0.8, 0.30],
                [0.5, 0.80, 0.6, 0.20],
            ]
        ],
        dtype=np.float32,
    )
    order_logits = np.zeros((1, num_queries, num_queries), dtype=np.float32)
    order_logits[0, 0, 1] = 5.0
    order_logits[0, 1, 2] = 5.0
    order_logits[0, 0, 2] = 5.0

    detector = OnnxLayoutDetector(
        tmp_path,
        session=_FakeOnnxSession(logits, pred_boxes, order_logits),
    )
    ocr = _FakeRapidOCR(
        [
            SimpleNamespace(
                boxes=[
                    # Inside doc_title region (y: 30..90 on 600px height)
                    [[60, 40], [200, 40], [200, 65], [60, 65]],
                    # Inside table region (y: 150..330 on 600px height)
                    [[60, 180], [140, 180], [140, 200], [60, 200]],
                    [[160, 180], [240, 180], [240, 200], [160, 200]],
                ],
                txts=["Annual Report", "Metric", "Value"],
                scores=[0.99, 0.98, 0.96],
            ),
        ]
    )
    table_html = (
        "<table><tr><th>Metric</th><th>Value</th></tr><tr><td>Rev</td><td>10</td></tr></table>"
    )
    table_engine = _FakeTableEngine(table_html)

    engine = OnnxOCREngine(
        layout_model_dir=tmp_path,
        layout_detector=detector,
        ocr_engine=ocr,
        table_engine=table_engine,
    )
    page_img = _sample_page_image(page_number=1, width=400, height=600)
    results = engine.parse_pages([page_img])

    assert len(results) == 1
    blocks = results[0].blocks
    assert [b.label for b in blocks] == ["title", "table", "figure"]
    # Full-page OCR called ONCE per page (not once per crop).
    assert len(ocr.calls) == 1
    assert isinstance(ocr.calls[0], np.ndarray)
    # SLANet-plus called ONLY for the table crop.
    assert len(table_engine.calls) == 1
    # Heading markdown and point scaling (render_scale=2.0).
    assert blocks[0].content_markdown == "# Annual Report"
    assert blocks[0].bbox_points == pytest.approx(tuple(v / 2.0 for v in blocks[0].bbox_pixels))
    # Table retains HTML + markdown + text.
    assert blocks[1].content_html == table_html
    assert "| Metric | Value |" in blocks[1].content_markdown
    assert "Rev\t10" in blocks[1].content_text
    # Figure skipped with placeholder markdown.
    assert blocks[2].content_markdown == "<!-- image -->"
    assert blocks[2].content_text == ""


def test_trueparse_ocr_v1_document_schema_and_exporters():
    page_img = _sample_page_image(page_number=1, width=400, height=600)
    from trueparse.backends.recognizer import OCRBlock, OCRPageResult

    page_res = OCRPageResult(
        page_number=1,
        blocks=[
            OCRBlock(
                id="p1_b0",
                index=0,
                label="header",
                bbox_pixels=(20.0, 10.0, 380.0, 30.0),
                bbox_points=(10.0, 5.0, 190.0, 15.0),
                confidence=0.95,
                content_markdown="CONFIDENTIAL",
                content_text="CONFIDENTIAL",
            ),
            OCRBlock(
                id="p1_b1",
                index=1,
                label="title",
                bbox_pixels=(20.0, 50.0, 380.0, 90.0),
                bbox_points=(10.0, 25.0, 190.0, 45.0),
                confidence=0.99,
                content_markdown="# Q4 Results",
                content_text="Q4 Results",
            ),
            OCRBlock(
                id="p1_b2",
                index=2,
                label="table",
                bbox_pixels=(20.0, 120.0, 380.0, 260.0),
                bbox_points=(10.0, 60.0, 190.0, 130.0),
                confidence=0.97,
                content_markdown="| Item | Amt |\n| --- | --- |\n| Rev | 42 |",
                content_text="Item\tAmt\nRev\t42",
                content_html="<table><tr><th>Item</th><th>Amt</th></tr><tr><td>Rev</td><td>42</td></tr></table>",
            ),
        ],
        engine_name="onnx_ppocrv6",
        elapsed_seconds=0.42,
    )
    sha = hashlib.sha256(b"%PDF-1.4").hexdigest()
    doc = build_ocr_document(
        source_sha256=sha,
        page_count=1,
        page_images=[page_img],
        page_results=[page_res],
        engine_name="onnx_ppocrv6",
        manifest={"mode": "ocr"},
    )
    # Round-trip through Document validation and schema version invariant.
    validated = Document.model_validate_json(doc.model_dump_json())
    assert validated.schema_version == SCHEMA_VERSION == "0.4.0"
    assert validated.provider_schema == "trueparse_ocr_v1"
    assert table_count(validated) == 1

    result = ParseResult(validated)
    md = result.render(ExportSpec(format="markdown"))
    assert "# Q4 Results" in md
    assert "| Item | Amt |" in md
    assert '<!-- PageHeader="CONFIDENTIAL" -->' in md

    md_no_margin = result.render(ExportSpec(format="markdown", include_repeated_margins=False))
    assert "CONFIDENTIAL" not in md_no_margin
    assert "# Q4 Results" in md_no_margin

    structured = json.loads(result.render(ExportSpec(view="structured")))
    assert structured["provider_schema"] == "trueparse_ocr_v1"
    assert structured["document"]["pages"][0]["blocks"][1]["content_text"] == "Q4 Results"

    text_view = json.loads(result.render(ExportSpec(view="text")))
    assert "Q4 Results" in text_view["pages"][0]["text"]
    assert "Rev\t42" in text_view["pages"][0]["text"]

    html = result.render(ExportSpec(format="html"))
    assert '<section data-page="1">' in html
    assert "Q4 Results" in html


def test_thread_budget_and_html_helpers():
    workers, threads = compute_thread_budget(4, ocr_workers=0)
    assert 1 <= workers <= 4
    assert threads >= 1
    assert compute_thread_budget(3, ocr_workers=2) == (
        2,
        max(1, (__import__("os").cpu_count() or 4) // 2),
    )

    simple = "<table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table>"
    assert html_table_to_markdown(simple) == "| A | B |\n| --- | --- |\n| 1 | 2 |"
    assert html_table_to_text(simple) == "A\tB\n1\t2"

    merged = '<table><tr><td colspan="2">Span</td></tr><tr><td>1</td><td>2</td></tr></table>'
    assert html_table_to_markdown(merged) == merged


def test_decode_paddle_detection_outputs_orders_and_clamps():
    rows = np.array(
        [
            [22.0, 0.90, 10.0, 300.0, 400.0, 420.0, 20.0],  # text second
            [6.0, 0.95, 10.0, 20.0, 500.0, 90.0, 5.0],  # doc_title first (clamped x1=400)
            [21.0, 0.20, 10.0, 120.0, 380.0, 250.0, 10.0],  # below threshold
        ],
        dtype=np.float32,
    )
    regions = decode_paddle_detection_outputs(
        boxes_tensor=rows,
        counts=np.array([3], dtype=np.int32),
        target_sizes=[(600, 400)],
        id2label=DEFAULT_ID2LABEL,
        threshold=0.5,
    )[0]
    assert [r.label for r in regions] == ["title", "text"]
    assert regions[0].bbox_pixels == pytest.approx((10.0, 20.0, 400.0, 90.0))


def test_blank_uniform_page_skips_layout_and_ocr(tmp_path):
    class _ForbiddenLayout:
        def detect(self, rgb):
            raise AssertionError("Layout should not run on uniform blank page")

        def close(self):
            pass

    class _ForbiddenOCR:
        def __call__(self, img):
            raise AssertionError("OCR should not run on uniform blank page")

    blank = PageImage(1, 0, 200.0, 300.0, 0, 2.0, np.full((600, 400, 3), 255, dtype=np.uint8))
    engine = OnnxOCREngine(
        layout_model_dir=tmp_path,
        layout_detector=_ForbiddenLayout(),
        ocr_engine=_ForbiddenOCR(),
    )
    res = engine.parse_pages([blank])
    assert len(res) == 1
    assert res[0].blocks == []


def test_zero_layout_boxes_and_unassigned_lines_are_preserved(tmp_path):
    from trueparse.backends.layout_onnx import LayoutRegion

    class _ZeroLayout:
        def detect(self, rgb):
            return []

        def close(self):
            pass

    ocr = _FakeRapidOCR(
        [
            SimpleNamespace(
                boxes=[[[20, 40], [280, 40], [280, 70], [20, 70]]],
                txts=["Recovered without layout box"],
                scores=[0.97],
            )
        ]
    )
    engine = OnnxOCREngine(
        layout_model_dir=tmp_path,
        layout_detector=_ZeroLayout(),
        ocr_engine=ocr,
    )
    res = engine.parse_pages([_sample_page_image()])
    assert len(res[0].blocks) == 1
    assert res[0].blocks[0].content_text == "Recovered without layout box"

    class _GapLayout:
        def detect(self, rgb):
            return [
                LayoutRegion(0, "text", "text", 0.9, (20.0, 20.0, 300.0, 60.0), 1),
                LayoutRegion(1, "text", "text", 0.9, (20.0, 150.0, 300.0, 200.0), 2),
                LayoutRegion(2, "text", "text", 0.9, (320.0, 20.0, 390.0, 200.0), 3),
            ]

        def close(self):
            pass

    ocr2 = _FakeRapidOCR(
        [
            SimpleNamespace(
                boxes=[
                    [[25, 25], [200, 25], [200, 50], [25, 50]],
                    [[25, 85], [250, 85], [250, 110], [25, 110]],
                    [[25, 160], [200, 160], [200, 190], [25, 190]],
                    [[325, 30], [385, 30], [385, 60], [325, 60]],
                ],
                txts=["Top left", "Missed middle", "Bottom left", "Right column"],
                scores=[0.99, 0.98, 0.99, 0.99],
            )
        ]
    )
    engine2 = OnnxOCREngine(
        layout_model_dir=tmp_path,
        layout_detector=_GapLayout(),
        ocr_engine=ocr2,
    )
    blocks = engine2.parse_pages([_sample_page_image()])[0].blocks
    assert [b.content_text for b in blocks] == [
        "Top left",
        "Missed middle",
        "Bottom left",
        "Right column",
    ]
    assert [b.index for b in blocks] == [0, 1, 2, 3]


def test_enable_tables_false_skips_table_engine(tmp_path):
    from trueparse.backends.layout_onnx import LayoutRegion

    class _TableLayout:
        def detect(self, rgb):
            return [LayoutRegion(0, "table", "table", 0.95, (20.0, 20.0, 300.0, 200.0), 1)]

        def close(self):
            pass

    table_engine = _FakeTableEngine("<table><tr><td>A</td></tr></table>")
    ocr = _FakeRapidOCR(
        [
            SimpleNamespace(
                boxes=[[[30, 30], [120, 30], [120, 55], [30, 55]]],
                txts=["Cell text"],
                scores=[0.99],
            )
        ]
    )
    engine = OnnxOCREngine(
        layout_model_dir=tmp_path,
        enable_tables=False,
        layout_detector=_TableLayout(),
        ocr_engine=ocr,
        table_engine=table_engine,
    )
    blocks = engine.parse_pages([_sample_page_image()])[0].blocks
    assert len(table_engine.calls) == 0
    assert blocks[0].content_html is None
    assert blocks[0].content_text == "Cell text"


def test_markdown_sanitizes_html_and_malformed_spans():
    malformed = (
        '<table><tr><td colspan="2px" onclick="alert(1)">X</td></tr></table><script>bad()</script>'
    )
    sanitized = html_table_to_markdown(malformed)
    assert "<script" not in sanitized.lower()
    assert "onclick" not in sanitized.lower()

    from trueparse.backends.ocr_codec import _sanitize_table_html

    hostile = (
        '<table><thead><tr><th colspan="2" onclick="x()">H<br/>1</th></tr></thead>'
        "<tbody><tr>"
        '<td><img/onerror=alert(1) src=x><a href="javascript:alert(1)">R&amp;D</a></td>'
        "<td><iframe src='https://evil'>drop</iframe><svg><script>x()</script></svg>"
        "<style>body{display:none}</style>Ok</td>"
        "</tr><tr>"
        '<td rowspan="2" colspan="3px">Keep</td>'
        "</tr></tbody></table>"
        "<script>bad()</script >"
        '<script>bad2()</script x=">">'
        "<scr<script></script>ipt>nested()</script>"
        "<script>unclosed()"
    )
    clean_html = _sanitize_table_html(hostile)
    for forbidden in (
        "<script",
        "<img",
        "<iframe",
        "<svg",
        "<style",
        "<a ",
        "onclick",
        "onerror",
        "javascript:",
        "bad()",
        "bad2()",
        "unclosed()",
        "drop",
    ):
        assert forbidden not in clean_html.lower(), f"leaked {forbidden!r} in {clean_html!r}"
    assert '<th colspan="2">H<br>1</th>' in clean_html
    assert "<td>R&amp;D</td>" in clean_html
    assert "<td>Ok</td>" in clean_html
    assert '<td rowspan="2">Keep</td>' in clean_html
    assert clean_html.startswith("<table>") and "</table>" in clean_html
    assert "<script" not in html_table_to_markdown("<script>alert(1)</script>").lower()

    doc = build_ocr_document(
        source_sha256=hashlib.sha256(b"%PDF-1.4").hexdigest(),
        page_count=1,
        page_images=[_sample_page_image()],
        page_results=[
            OCRPageResult(
                page_number=1,
                blocks=[
                    OCRBlock(
                        id="p1_b0",
                        index=0,
                        label="text",
                        bbox_pixels=(0, 0, 100, 20),
                        bbox_points=(0, 0, 50, 10),
                        confidence=0.9,
                        content_markdown="Safe <script>alert(1)</script> R&D",
                        content_text="Safe <script>alert(1)</script> R&D",
                    )
                ],
                engine_name="onnx_ppocrv6",
            )
        ],
        engine_name="onnx_ppocrv6",
    )
    md = ParseResult(doc).render(ExportSpec(format="markdown"))
    assert "<script>" not in md.lower()
    assert "&lt;script>" in md
    assert "R&D" in md


def test_resolve_ocr_engine_prefers_onnx_when_vllm_missing(monkeypatch):
    from trueparse.models import _resolve_ocr_engine

    monkeypatch.setattr("trueparse.models.importlib.util.find_spec", lambda name: None)
    assert _resolve_ocr_engine("auto", "auto") == "onnx"
    assert _resolve_ocr_engine("cuda", "auto") == "vlm"
    assert _resolve_ocr_engine("auto", "vlm") == "vlm"
    assert _resolve_ocr_engine("auto", "onnx") == "onnx"


def test_orientation_rotate_upright_and_offline_missing_asset_error(tmp_path):
    from trueparse.backends.onnx_ocr import _build_default_rapidocr, _build_default_table_engine
    from trueparse.backends.orientation_onnx import (
        OnnxOrientationClassifier,
        preprocess_orientation_rgb,
        rotate_upright,
    )
    from trueparse.exceptions import BackendUnavailableError

    rgb = np.zeros((120, 80, 3), dtype=np.uint8)
    blob = preprocess_orientation_rgb(rgb)
    assert blob.shape == (1, 3, 224, 224)
    assert blob.dtype == np.float32
    assert rotate_upright(rgb, 90).shape == (80, 120, 3)
    assert rotate_upright(rgb, 270).shape == (80, 120, 3)
    assert rotate_upright(rgb, 180).shape == (120, 80, 3)

    class _FakeOriSession:
        def get_inputs(self):
            return [_FakeTensorInfo("x")]

        def get_outputs(self):
            return [_FakeTensorInfo("fetch_name_0")]

        def run(self, names, feed):
            return [np.array([[0.01, 0.95, 0.02, 0.02]], dtype=np.float32)]

    clf = OnnxOrientationClassifier(tmp_path, session=_FakeOriSession())
    oriented, angle = clf.orient_upright(rgb)
    assert angle == 90
    assert oriented.shape == (80, 120, 3)

    with pytest.raises(BackendUnavailableError, match="offline"):
        _build_default_rapidocr(None, 2)
    with pytest.raises(BackendUnavailableError, match="offline"):
        _build_default_rapidocr(tmp_path, 2)
    with pytest.raises(BackendUnavailableError, match="offline"):
        _build_default_table_engine(None, 2)
    with pytest.raises(BackendUnavailableError, match="offline"):
        _build_default_table_engine(tmp_path, 2)


def test_rapidocr_disables_line_cls_and_empty_margins_omitted(tmp_path, monkeypatch):
    import sys
    import types

    from trueparse.backends.onnx_ocr import _build_default_rapidocr

    captured = {}

    class _FakeEnum:
        PPOCRV6 = "ppocrv6"
        ONNXRUNTIME = "onnxruntime"

    class _FakeRapidOCR:
        def __init__(self, params):
            captured.update(params)

    monkeypatch.setitem(
        sys.modules,
        "rapidocr",
        types.SimpleNamespace(
            EngineType=_FakeEnum,
            OCRVersion=_FakeEnum,
            RapidOCR=_FakeRapidOCR,
        ),
    )
    for name in (
        "PP-OCRv6_det_small.onnx",
        "PP-OCRv6_rec_small.onnx",
        "ch_ppocr_mobile_v2.0_cls_mobile.onnx",
    ):
        (tmp_path / name).write_bytes(b"onnx")

    _build_default_rapidocr(tmp_path, 2)
    assert captured["Global.use_cls"] is False

    doc = build_ocr_document(
        source_sha256=hashlib.sha256(b"%PDF-1.4").hexdigest(),
        page_count=1,
        page_images=[_sample_page_image()],
        page_results=[
            OCRPageResult(
                page_number=1,
                blocks=[
                    OCRBlock(
                        id="p1_b0",
                        index=0,
                        label="text",
                        bbox_pixels=(0, 0, 100, 20),
                        bbox_points=(0, 0, 50, 10),
                        confidence=0.9,
                        content_markdown="Body line",
                        content_text="Body line",
                    ),
                    OCRBlock(
                        id="p1_b1",
                        index=1,
                        label="footer",
                        bbox_pixels=(0, 280, 100, 300),
                        bbox_points=(0, 140, 50, 150),
                        confidence=0.8,
                        content_markdown="",
                        content_text="   ",
                    ),
                ],
                engine_name="onnx_ppocrv6",
            )
        ],
        engine_name="onnx_ppocrv6",
    )
    md = ParseResult(doc).render(ExportSpec(format="markdown"))
    assert "Body line" in md
    assert "PageFooter" not in md
    assert "PageHeader" not in md
