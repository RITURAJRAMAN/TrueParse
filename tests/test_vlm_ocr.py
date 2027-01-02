"""Phase 3 tests for in-process GPU VLM OCR engine (prompt mapping and cross-page batching)."""

# ruff: noqa: E402

from __future__ import annotations

import base64

import pytest
from PIL import Image

np = pytest.importorskip("numpy")

from trueparse.backends.layout_onnx import LayoutRegion
from trueparse.backends.recognizer import PageImage
from trueparse.backends.vlm_ocr import (
    ENGINE_NAME_VLLM,
    VlmOCREngine,
    _VllmGenerator,
    format_vlm_prompt,
    prompt_for_label,
)


class _FakeBatchLayout:
    def __init__(self, per_page_regions: list[list[LayoutRegion]]):
        self._per_page = per_page_regions
        self.calls: list[list[np.ndarray]] = []
        self.closed = False

    def detect_batch(self, images: list[np.ndarray]) -> list[list[LayoutRegion]]:
        self.calls.append(images)
        return self._per_page[: len(images)]

    def close(self) -> None:
        self.closed = True


class _RecordingGenerator:
    engine_name = ENGINE_NAME_VLLM

    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self.batches: list[list] = []
        self.closed = False

    def generate_batch(self, requests: list) -> list[str]:
        self.batches.append(list(requests))
        return self._responses[: len(requests)]

    def close(self) -> None:
        self.closed = True


def _page(page_number: int) -> PageImage:
    rgb = np.full((600, 400, 3), 240, dtype=np.uint8)
    return PageImage(
        page_number=page_number,
        page_index=page_number - 1,
        width_points=200.0,
        height_points=300.0,
        rotation=0,
        render_scale=2.0,
        rgb=rgb,
    )


def test_official_task_prompt_mapping():
    assert prompt_for_label("table") == "Table Recognition:"
    assert prompt_for_label("formula") == "Formula Recognition:"
    assert prompt_for_label("chart") == "Chart Recognition:"
    assert prompt_for_label("text") == "OCR:"
    assert prompt_for_label("title") == "OCR:"
    assert prompt_for_label("caption") == "OCR:"
    assert prompt_for_label("header") == "OCR:"
    assert prompt_for_label("footer") == "OCR:"
    assert prompt_for_label("footnote") == "OCR:"

    wrapped = format_vlm_prompt("Table Recognition:")
    assert "<|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>Table Recognition:" in wrapped
    assert wrapped.startswith("<|begin_of_sentence|>User: ")
    assert wrapped.endswith("\nAssistant:\n")


def test_cross_page_single_batched_generate_and_zero_png_roundtrip(tmp_path, monkeypatch):
    def forbidden_save(*args, **kwargs):
        raise AssertionError("PNG encoding is forbidden in the VLM OCR pipeline")

    def forbidden_b64(*args, **kwargs):
        raise AssertionError("base64 encoding is forbidden in the VLM OCR pipeline")

    monkeypatch.setattr(Image.Image, "save", forbidden_save)
    monkeypatch.setattr(base64, "b64encode", forbidden_b64)

    layout = _FakeBatchLayout(
        [
            [
                LayoutRegion(0, "doc_title", "title", 0.99, (10.0, 10.0, 390.0, 60.0), 1),
                LayoutRegion(1, "table", "table", 0.98, (10.0, 80.0, 390.0, 260.0), 2),
                LayoutRegion(2, "image", "figure", 0.95, (10.0, 280.0, 390.0, 400.0), 3),
            ],
            [
                LayoutRegion(0, "display_formula", "formula", 0.97, (20.0, 20.0, 380.0, 90.0), 1),
                LayoutRegion(1, "chart", "chart", 0.96, (20.0, 120.0, 380.0, 320.0), 2),
                LayoutRegion(2, "text", "text", 0.99, (20.0, 340.0, 380.0, 460.0), 3),
            ],
        ]
    )
    table_html = "<table><tr><th>Item</th><th>Val</th></tr><tr><td>Rev</td><td>5</td></tr></table>"
    generator = _RecordingGenerator(
        [
            "Quarterly Report",
            table_html,
            "E = mc^2",
            "Bar chart showing Q1-Q4 growth",
            "Strong operational execution.",
        ]
    )

    engine = VlmOCREngine(
        layout_model_dir=tmp_path,
        model_dir=tmp_path,
        layout_detector=layout,
        generator=generator,
    )
    results = engine.parse_pages([_page(1), _page(2)])

    # Layout called once with both pages batched.
    assert len(layout.calls) == 1
    assert len(layout.calls[0]) == 2
    # Generator called ONCE with all 5 non-figure crops across both pages.
    assert len(generator.batches) == 1
    batch = generator.batches[0]
    assert len(batch) == 5
    assert [req.prompt for req in batch] == [
        "OCR:",
        "Table Recognition:",
        "Formula Recognition:",
        "Chart Recognition:",
        "OCR:",
    ]
    assert all(isinstance(req.image, Image.Image) for req in batch)

    # Verify reassembly in reading order.
    assert [b.label for b in results[0].blocks] == ["title", "table", "figure"]
    assert results[0].blocks[0].content_markdown == "# Quarterly Report"
    assert results[0].blocks[0].bbox_points == pytest.approx((5.0, 5.0, 195.0, 30.0))
    assert results[0].blocks[1].content_html == table_html
    assert "| Item | Val |" in results[0].blocks[1].content_markdown
    assert results[0].blocks[2].content_markdown == "<!-- image -->"

    assert [b.label for b in results[1].blocks] == ["formula", "chart", "text"]
    assert results[1].blocks[0].content_markdown == "$$\nE = mc^2\n$$"
    assert results[1].blocks[1].content_text == "Bar chart showing Q1-Q4 growth"
    assert results[1].blocks[2].content_text == "Strong operational execution."

    engine.close()
    assert generator.closed is True
    assert layout.closed is True


def test_vllm_generator_batches_all_requests_in_one_generate_call():
    class _FakeOutput:
        def __init__(self, text: str):
            self.outputs = [type("_Text", (), {"text": text})()]

    class _FakeLLM:
        def __init__(self):
            self.calls = []

        def generate(self, payloads, sampling_params=None):
            self.calls.append((payloads, sampling_params))
            return [_FakeOutput(f"out-{i}") for i in range(len(payloads))]

    gen = object.__new__(_VllmGenerator)
    gen._chunk_size = 128
    gen._sampling = object()
    gen._llm = _FakeLLM()

    from trueparse.backends.vlm_ocr import _CropRequest

    img = Image.new("RGB", (32, 32), "white")
    reqs = [
        _CropRequest(
            0, LayoutRegion(0, "text", "text", 0.9, (0, 0, 32, 32), 1), (0, 0, 16, 16), img, "OCR:"
        ),
        _CropRequest(
            1,
            LayoutRegion(0, "table", "table", 0.9, (0, 0, 32, 32), 1),
            (0, 0, 16, 16),
            img,
            "Table Recognition:",
        ),
    ]
    outs = gen.generate_batch(reqs)
    assert outs == ["out-0", "out-1"]
    assert len(gen._llm.calls) == 1
    assert len(gen._llm.calls[0][0]) == 2
    assert gen._llm.calls[0][0][1]["multi_modal_data"]["image"] is img


def test_otsl_table_decoding_for_paddleocr_vl():
    from trueparse.backends.ocr_codec import (
        html_table_to_markdown,
        html_table_to_text,
        otsl_to_html,
    )
    from trueparse.backends.vlm_ocr import _format_block_contents

    otsl = "<ecel><fcel>Q2'26<fcel>Q1'26<nl><fcel>Revenues<fcel>$61,529<fcel>$60,130<nl>"
    html = otsl_to_html(otsl)
    assert html == (
        "<table><tr><th></th><th>Q2'26</th><th>Q1'26</th></tr>"
        "<tr><td>Revenues</td><td>$61,529</td><td>$60,130</td></tr></table>"
    )
    assert "| Revenues | $61,529 | $60,130 |" in html_table_to_markdown(html)
    assert "Revenues\t$61,529\t$60,130" in html_table_to_text(html)

    # Merged-cell OTSL (colspan + rowspan)
    merged_otsl = "<fcel>Group<lcel><fcel>Total<nl><fcel>A<fcel>B<ucel><nl>"
    merged_html = otsl_to_html(merged_otsl)
    assert 'colspan="2"' in merged_html
    assert 'rowspan="2"' in merged_html

    # End-to-end block formatting uses OTSL decoder automatically
    region = LayoutRegion(0, "table", "table", 0.99, (0, 0, 100, 100), 1)
    md, txt, out_html = _format_block_contents(region, otsl)
    assert "&lt;fcel" not in md
    assert "| Revenues | $61,529 | $60,130 |" in md
    assert "Revenues\t$61,529" in txt
    assert out_html == html


def test_transformers_batch_area_sorting_preserves_order():
    import contextlib

    from trueparse.backends.vlm_ocr import _CropRequest, _TransformersBatchGenerator

    seen_sizes = []

    class _FakeTensor:
        def __init__(self, shape=(1, 1)):
            self.shape = shape

        def is_floating_point(self):
            return False

        def to(self, device, dtype=None):
            return self

        def __getitem__(self, item):
            return self

    class _FakeProcessor:
        def __call__(self, text, images, padding=True, return_tensors="pt"):
            seen_sizes.append([im.size[0] * im.size[1] for im in images])
            return {"input_ids": _FakeTensor((len(images), 3))}

        def batch_decode(
            self, trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        ):
            return [f"sz-{a}" for a in seen_sizes[-1]]

    class _FakeModel:
        def generate(self, **kwargs):
            return _FakeTensor()

    class _FakeTorch:
        @staticmethod
        def inference_mode():
            return contextlib.nullcontext()

    gen = object.__new__(_TransformersBatchGenerator)
    gen._torch = _FakeTorch()
    gen._device = "cpu"
    gen._dtype = None
    gen._max_tokens = 16
    gen._batch_size = 2
    gen._processor = _FakeProcessor()
    gen._model = _FakeModel()

    big = Image.new("RGB", (100, 100), "white")  # 10000
    small = Image.new("RGB", (10, 10), "white")  # 100
    med = Image.new("RGB", (40, 40), "white")  # 1600
    reqs = [
        _CropRequest(
            0, LayoutRegion(0, "text", "text", 0.9, (0, 0, 10, 10), 1), (0, 0, 5, 5), big, "OCR:"
        ),
        _CropRequest(
            0, LayoutRegion(1, "text", "text", 0.9, (0, 0, 10, 10), 2), (0, 0, 5, 5), small, "OCR:"
        ),
        _CropRequest(
            0, LayoutRegion(2, "text", "text", 0.9, (0, 0, 10, 10), 3), (0, 0, 5, 5), med, "OCR:"
        ),
    ]
    outs = gen.generate_batch(reqs)
    assert seen_sizes == [[100, 1600], [10000]]
    assert outs == ["sz-10000", "sz-100", "sz-1600"]
