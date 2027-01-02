"""In-process GPU VLM OCR engine: PP-DocLayoutV4 (ONNX) + PaddleOCR-VL-1.8.

Primary path (Linux/WSL2/Docker): embedded ``vllm.LLM`` with cross-page batched
region generation. Native Windows CUDA fallback: left-padded batched
``transformers`` ``AutoModelForImageTextToText`` with ``sdpa`` and KV caching.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .layout_onnx import LayoutRegion, OnnxLayoutDetector, rectify_page_rgb
from .ocr_codec import html_table_to_markdown, html_table_to_text, is_otsl_table, otsl_to_html
from .recognizer import OCRBlock, OCRPageResult, PageImage

ENGINE_NAME_VLLM = "vlm_paddleocr_vl_1.8_vllm"
ENGINE_NAME_TRANSFORMERS = "vlm_paddleocr_vl_1.8_transformers"

TASK_PROMPTS: dict[str, str] = {
    "table": "Table Recognition:",
    "formula": "Formula Recognition:",
    "chart": "Chart Recognition:",
}
DEFAULT_PROMPT = "OCR:"

DEFAULT_VLLM_CHUNK_SIZE = 128
DEFAULT_TRANSFORMERS_BATCH_SIZE = 16
DEFAULT_MAX_TOKENS = 4096


def prompt_for_label(label: str) -> str:
    """Return the official PaddleOCR-VL-1.8 task prompt for a canonical region label."""
    return TASK_PROMPTS.get(label, DEFAULT_PROMPT)


def format_vlm_prompt(task_prompt: str) -> str:
    """Wrap an official task prompt in PaddleOCR-VL-1.8's exact chat template."""
    return (
        "<|begin_of_sentence|>User: "
        "<|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>"
        f"{task_prompt}\nAssistant:\n"
    )


def _crop_rgb(
    rgb: np.ndarray,
    bbox_pixels: tuple[float, float, float, float],
) -> np.ndarray | None:
    height, width = rgb.shape[:2]
    x0 = max(0, min(width, int(np.floor(bbox_pixels[0]))))
    y0 = max(0, min(height, int(np.floor(bbox_pixels[1]))))
    x1 = max(0, min(width, int(np.ceil(bbox_pixels[2]))))
    y1 = max(0, min(height, int(np.ceil(bbox_pixels[3]))))
    if x1 <= x0 or y1 <= y0:
        return None
    return np.ascontiguousarray(rgb[y0:y1, x0:x1])


def _bbox_px_to_points(
    bbox_pixels: tuple[float, float, float, float],
    render_scale: float,
) -> tuple[float, float, float, float]:
    scale = render_scale if render_scale > 0 else 1.0
    return (
        bbox_pixels[0] / scale,
        bbox_pixels[1] / scale,
        bbox_pixels[2] / scale,
        bbox_pixels[3] / scale,
    )


def _format_block_contents(region: LayoutRegion, raw_text: str) -> tuple[str, str, str | None]:
    """Map raw VLM output into ``(content_markdown, content_text, content_html)``."""
    stripped = raw_text.strip()
    if not stripped:
        return "", "", None
    if region.label == "table":
        if is_otsl_table(stripped):
            html = otsl_to_html(stripped)
            return html_table_to_markdown(html), html_table_to_text(html), html
        if "<table" in stripped.lower():
            return html_table_to_markdown(stripped), html_table_to_text(stripped), stripped
        return stripped, stripped, None
    if region.raw_label == "doc_title":
        return f"# {stripped}" if not stripped.startswith("#") else stripped, stripped, None
    if region.label == "title":
        return f"## {stripped}" if not stripped.startswith("#") else stripped, stripped, None
    if region.label == "formula":
        if stripped.startswith("$") and stripped.endswith("$"):
            return stripped, stripped, None
        return f"$$\n{stripped}\n$$", stripped, None
    return stripped, stripped, None


@dataclass(frozen=True)
class _CropRequest:
    page_idx: int
    region: LayoutRegion
    bbox_points: tuple[float, float, float, float]
    image: Any  # PIL.Image.Image created directly from RGB np.ndarray (no PNG/base64)
    prompt: str


class _VllmGenerator:
    """In-process vLLM engine with continuous cross-page batching."""

    engine_name = ENGINE_NAME_VLLM

    def __init__(
        self,
        model_dir: Path,
        *,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        chunk_size: int = DEFAULT_VLLM_CHUNK_SIZE,
    ) -> None:
        import torch
        from vllm import LLM, SamplingParams

        self._chunk_size = chunk_size
        self._sampling = SamplingParams(temperature=0.0, max_tokens=max_tokens)
        has_cuda = torch.cuda.is_available()
        dtype = (
            "bfloat16"
            if has_cuda and torch.cuda.is_bf16_supported(including_emulation=False)
            else "float16"
        )
        total_vram_gb = (
            torch.cuda.get_device_properties(0).total_memory / (1024**3) if has_cuda else 0.0
        )
        # Keep KV-cache profiling bounded on 6-8 GB cards while staying fast on larger GPUs.
        max_model_len = max(8192, max_tokens + 2048)
        max_num_batched_tokens = 4096 if 0 < total_vram_gb < 12 else 16384
        self._llm = LLM(
            model=str(model_dir),
            dtype=dtype,
            max_model_len=max_model_len,
            max_num_batched_tokens=max_num_batched_tokens,
            enable_prefix_caching=False,
            mm_processor_cache_gb=0,
            gpu_memory_utilization=0.80,
        )

    def generate_batch(self, requests: list[_CropRequest]) -> list[str]:
        if not requests:
            return []
        outputs: list[str] = []
        for start in range(0, len(requests), self._chunk_size):
            chunk = requests[start : start + self._chunk_size]
            payloads = [
                {
                    "prompt": format_vlm_prompt(req.prompt),
                    "multi_modal_data": {"image": req.image},
                }
                for req in chunk
            ]
            responses = self._llm.generate(payloads, sampling_params=self._sampling)
            for response in responses:
                text = response.outputs[0].text if response.outputs else ""
                outputs.append(str(text))
        return outputs

    def close(self) -> None:
        self._llm = None


class _TransformersBatchGenerator:
    """Native Windows CUDA fallback using left-padded batched ``generate()`` with SDPA."""

    engine_name = ENGINE_NAME_TRANSFORMERS

    def __init__(
        self,
        model_dir: Path,
        *,
        device: str = "cuda",
        max_tokens: int = DEFAULT_MAX_TOKENS,
        batch_size: int = DEFAULT_TRANSFORMERS_BATCH_SIZE,
    ) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self._torch = torch
        self._device = device
        self._max_tokens = max_tokens
        self._batch_size = max(1, batch_size)
        if device == "cuda" and torch.cuda.is_available():
            dtype = (
                torch.bfloat16
                if torch.cuda.is_bf16_supported(including_emulation=False)
                else torch.float16
            )
        else:
            dtype = torch.float32
        self._dtype = dtype
        self._processor = AutoProcessor.from_pretrained(
            str(model_dir),
            local_files_only=True,
        )
        tokenizer = getattr(self._processor, "tokenizer", None)
        if tokenizer is not None:
            tokenizer.padding_side = "left"
            if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
                tokenizer.pad_token_id = tokenizer.eos_token_id
        self._model = AutoModelForImageTextToText.from_pretrained(
            str(model_dir),
            dtype=dtype,
            attn_implementation="sdpa",
            local_files_only=True,
        ).to(device)
        self._model.eval()

    def generate_batch(self, requests: list[_CropRequest]) -> list[str]:
        if not requests:
            return []
        torch = self._torch
        # Group crops of similar pixel area to minimize attention/padding waste across batches.
        order = sorted(
            range(len(requests)),
            key=lambda i: requests[i].image.size[0] * requests[i].image.size[1],
        )
        results = [""] * len(requests)
        with torch.inference_mode():
            for start in range(0, len(order), self._batch_size):
                batch_indices = order[start : start + self._batch_size]
                chunk = [requests[i] for i in batch_indices]
                texts = [format_vlm_prompt(req.prompt) for req in chunk]
                images = [req.image for req in chunk]
                inputs = self._processor(
                    text=texts,
                    images=images,
                    padding=True,
                    return_tensors="pt",
                )
                inputs = {
                    key: (
                        val.to(self._device, dtype=self._dtype)
                        if val.is_floating_point()
                        else val.to(self._device)
                    )
                    for key, val in inputs.items()
                }
                input_len = int(inputs["input_ids"].shape[1])
                generated = self._model.generate(
                    **inputs,
                    max_new_tokens=self._max_tokens,
                    do_sample=False,
                    use_cache=True,
                )
                trimmed = generated[:, input_len:]
                decoded = self._processor.batch_decode(
                    trimmed,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                for req_idx, item in zip(batch_indices, decoded):
                    results[req_idx] = str(item)
        return results

    def close(self) -> None:
        self._model = None
        self._processor = None
        import gc

        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()


def _select_default_generator(
    model_dir: Path,
    *,
    device: str,
    max_tokens: int,
    chunk_size: int,
    batch_size: int,
) -> Any:
    if sys.platform != "win32":
        try:
            return _VllmGenerator(model_dir, max_tokens=max_tokens, chunk_size=chunk_size)
        except ImportError:
            pass
    return _TransformersBatchGenerator(
        model_dir,
        device=device,
        max_tokens=max_tokens,
        batch_size=batch_size,
    )


class VlmOCREngine:
    """Cross-page batched GPU VLM OCR engine implementing ``Recognizer``."""

    def __init__(
        self,
        *,
        layout_model_dir: str | Path,
        model_dir: str | Path,
        device: str = "cuda",
        ocr_rectify: bool = True,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        chunk_size: int = DEFAULT_VLLM_CHUNK_SIZE,
        batch_size: int = DEFAULT_TRANSFORMERS_BATCH_SIZE,
        layout_detector: OnnxLayoutDetector | None = None,
        generator: Any | None = None,
    ) -> None:
        self.layout_model_dir = Path(layout_model_dir)
        self.model_dir = Path(model_dir)
        self.device = device
        self.ocr_rectify = ocr_rectify
        self._max_tokens = max_tokens
        self._chunk_size = chunk_size
        self._batch_size = batch_size
        self._layout = layout_detector
        self._generator = generator
        self.engine_name = (
            getattr(generator, "engine_name", ENGINE_NAME_VLLM)
            if generator is not None
            else (ENGINE_NAME_TRANSFORMERS if sys.platform == "win32" else ENGINE_NAME_VLLM)
        )

    def _ensure_loaded(self) -> tuple[OnnxLayoutDetector, Any]:
        if self._layout is None:
            self._layout = OnnxLayoutDetector(self.layout_model_dir, device=self.device)
        if self._generator is None:
            self._generator = _select_default_generator(
                self.model_dir,
                device=self.device,
                max_tokens=self._max_tokens,
                chunk_size=self._chunk_size,
                batch_size=self._batch_size,
            )
            self.engine_name = getattr(self._generator, "engine_name", self.engine_name)
        return self._layout, self._generator

    def parse_pages(self, pages: list[PageImage]) -> list[OCRPageResult]:
        """Detect layout for all pages and recognize all crops in one batched call."""
        if not pages:
            return []
        from PIL import Image

        started = time.perf_counter()
        layout, generator = self._ensure_loaded()
        if hasattr(layout, "detect_batch_with_warp"):
            all_regions, all_warps = layout.detect_batch_with_warp([page.rgb for page in pages])
            if self.ocr_rectify:
                rectified_pages: list[PageImage] = []
                rerun_indices: list[int] = []
                for idx, (page, warp) in enumerate(zip(pages, all_warps)):
                    if warp is None:
                        rectified_pages.append(page)
                        continue
                    rectified, corrected_cw, applied_residual = rectify_page_rgb(page.rgb, warp)
                    if corrected_cw != 0 or applied_residual != 0.0:
                        rectified_pages.append(
                            PageImage(
                                page_number=page.page_number,
                                page_index=page.page_index,
                                width_points=(
                                    page.height_points
                                    if corrected_cw in (90, 270)
                                    else page.width_points
                                ),
                                height_points=(
                                    page.width_points
                                    if corrected_cw in (90, 270)
                                    else page.height_points
                                ),
                                rotation=(page.rotation + corrected_cw) % 360,
                                render_scale=page.render_scale,
                                rgb=rectified,
                            )
                        )
                        rerun_indices.append(idx)
                    else:
                        rectified_pages.append(page)
                pages = rectified_pages
                if rerun_indices:
                    redetected = layout.detect_batch([pages[idx].rgb for idx in rerun_indices])
                    all_regions = list(all_regions)
                    for idx, regions in zip(rerun_indices, redetected):
                        all_regions[idx] = regions
        else:
            all_regions = layout.detect_batch([page.rgb for page in pages])

        page_blocks: list[list[OCRBlock]] = [[] for _ in pages]
        requests: list[_CropRequest] = []
        for page_idx, (page, regions) in enumerate(zip(pages, all_regions)):
            for region in regions:
                bbox_points = _bbox_px_to_points(region.bbox_pixels, page.render_scale)
                block_id = f"p{page.page_number}_b{region.index}"
                if region.label == "figure":
                    page_blocks[page_idx].append(
                        OCRBlock(
                            id=block_id,
                            index=region.index,
                            label="figure",
                            bbox_pixels=region.bbox_pixels,
                            bbox_points=bbox_points,
                            confidence=region.score,
                            content_markdown="<!-- image -->",
                            content_text="",
                            content_html=None,
                            quad_points=region.quad_points,
                        )
                    )
                    continue
                crop_rgb = _crop_rgb(page.rgb, region.bbox_pixels)
                if crop_rgb is None or crop_rgb.size == 0:
                    continue
                crop_h, crop_w = crop_rgb.shape[:2]
                if max(crop_h, crop_w) >= 200 * max(1, min(crop_h, crop_w)):
                    # PaddleOCR-VL smart_resize rejects extreme aspect ratios (>= 200).
                    continue
                crop_pil = Image.fromarray(crop_rgb, mode="RGB")
                requests.append(
                    _CropRequest(
                        page_idx=page_idx,
                        region=region,
                        bbox_points=bbox_points,
                        image=crop_pil,
                        prompt=prompt_for_label(region.label),
                    )
                )

        raw_texts = generator.generate_batch(requests) if requests else []
        if len(raw_texts) != len(requests):
            raise RuntimeError(
                f"VLM generator returned {len(raw_texts)} outputs for {len(requests)} crops"
            )

        for req, raw_text in zip(requests, raw_texts):
            page = pages[req.page_idx]
            content_md, content_text, content_html = _format_block_contents(req.region, raw_text)
            page_blocks[req.page_idx].append(
                OCRBlock(
                    id=f"p{page.page_number}_b{req.region.index}",
                    index=req.region.index,
                    label=req.region.label,
                    bbox_pixels=req.region.bbox_pixels,
                    bbox_points=req.bbox_points,
                    confidence=req.region.score,
                    content_markdown=content_md,
                    content_text=content_text,
                    content_html=content_html,
                    quad_points=req.region.quad_points,
                )
            )

        per_page_elapsed = (time.perf_counter() - started) / len(pages)
        results: list[OCRPageResult] = []
        for page_idx, page in enumerate(pages):
            ordered_blocks = sorted(page_blocks[page_idx], key=lambda block: block.index)
            results.append(
                OCRPageResult(
                    page_number=page.page_number,
                    blocks=ordered_blocks,
                    issues=[],
                    engine_name=self.engine_name,
                    elapsed_seconds=per_page_elapsed,
                )
            )
        return results

    def close(self) -> None:
        if self._generator is not None:
            close_gen = getattr(self._generator, "close", None)
            if callable(close_gen):
                close_gen()
            self._generator = None
        if self._layout is not None:
            self._layout.close()
            self._layout = None
