"""Pure ONNX/OpenVINO CPU OCR engine: PP-DocLayoutV4 + RapidOCR (PP-OCRv6) + SLANet-plus."""

from __future__ import annotations

import importlib.util
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ..exceptions import BackendUnavailableError
from .layout_onnx import LayoutRegion, OnnxLayoutDetector, rectify_page_rgb
from .ocr_codec import html_table_to_markdown, html_table_to_text
from .recognizer import OCRBlock, OCRPageResult, PageImage

ENGINE_NAME = "onnx_ppocrv6"


def resolve_ocr_runtime(ocr_runtime: str = "auto") -> Literal["openvino", "onnxruntime"]:
    """Resolve ``ocr_runtime`` to ``'openvino'`` or ``'onnxruntime'``."""
    if ocr_runtime == "onnxruntime":
        return "onnxruntime"
    has_ov = importlib.util.find_spec("openvino") is not None
    if ocr_runtime == "openvino":
        if not has_ov:
            raise BackendUnavailableError(
                "ocr_runtime='openvino' requires the openvino package; install openvino>=2025.0."
            )
        return "openvino"
    return "openvino" if has_ov else "onnxruntime"


def _physical_core_count() -> int:
    try:
        import psutil

        count = psutil.cpu_count(logical=False)
        if isinstance(count, int) and count > 0:
            return count
    except Exception:
        pass
    return max(1, (os.cpu_count() or 4) // 2)


def compute_thread_budget(num_pages: int, ocr_workers: int = 0) -> tuple[int, int]:
    """Return ``(page_workers, ort_threads)`` without oversubscribing physical cores."""
    physical = _physical_core_count()
    if ocr_workers > 0:
        page_workers = max(1, min(num_pages if num_pages > 0 else 1, ocr_workers))
        ort_threads = max(1, physical // page_workers)
        return page_workers, ort_threads
    # On 8-core Ryzen 7 + OpenVINO/INT8 ONNX, a single shared engine using physical cores
    # avoids OpenVINO shape-cache duplication and cuts both latency (1.48 vs 2.72 s/p) and RSS (4x).
    return 1, max(1, min(8, physical))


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


def _rgb_to_bgr(rgb: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(rgb[..., ::-1])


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


def _format_region_markdown(region: LayoutRegion, text: str) -> str:
    stripped = text.strip()
    if not stripped:
        return ""
    if region.raw_label == "doc_title":
        return f"# {stripped}"
    if region.label == "title":
        return f"## {stripped}"
    if region.label == "formula":
        if stripped.startswith("$") and stripped.endswith("$"):
            return stripped
        return f"$$\n{stripped}\n$$"
    return stripped


def _extract_rapidocr_result(output: Any) -> tuple[list[Any], list[str], list[float]]:
    """Normalize RapidOCR 3.x output into ``(boxes, txts, scores)`` lists."""
    if output is None:
        return [], [], []
    if isinstance(output, tuple):
        # Backwards-compatible tuple fallback: (rows, elapse).
        rows = output[0] or []
        boxes = [row[0] for row in rows]
        txts = [str(row[1]) for row in rows]
        scores = [float(row[2]) for row in rows]
        return boxes, txts, scores
    boxes = list(output.boxes) if getattr(output, "boxes", None) is not None else []
    txts = [str(t) for t in (getattr(output, "txts", None) or [])]
    scores = [float(s) for s in (getattr(output, "scores", None) or [])]
    return boxes, txts, scores


def _resolve_model_file(model_dir: Path, filename: str) -> Path | None:
    direct = model_dir / filename
    if direct.is_file():
        return direct
    nested = model_dir / "onnx" / filename
    if nested.is_file():
        return nested
    return None


def _build_default_rapidocr(
    model_dir: Path | None,
    ort_threads: int,
    *,
    ocr_tier: str = "small",
    ocr_runtime: str = "auto",
    multi_page: bool = False,
) -> Any:
    use_throughput = multi_page
    from rapidocr import EngineType, OCRVersion, RapidOCR

    if model_dir is None:
        raise BackendUnavailableError(
            "RapidOCR offline model directory is required; automatic downloads are disabled."
        )
    runtime = resolve_ocr_runtime(ocr_runtime)
    use_openvino = runtime == "openvino"
    engine_type = EngineType.OPENVINO if use_openvino else EngineType.ONNXRUNTIME
    det_name = f"PP-OCRv6_det_{ocr_tier}.onnx"
    rec_name = f"PP-OCRv6_rec_{ocr_tier}.onnx"

    params: dict[str, Any] = {
        "Global.log_level": "error",
        # Full-page orientation is handled upright by PP-DocLayoutV4 warp_params;
        # RapidOCR's line-level 180-degree cls flips upright Latin lines into gibberish.
        "Global.use_cls": False,
        "Det.ocr_version": OCRVersion.PPOCRV6,
        "Rec.ocr_version": OCRVersion.PPOCRV6,
        "Det.engine_type": engine_type,
        "Cls.engine_type": EngineType.ONNXRUNTIME,
        "Rec.engine_type": engine_type,
        "Global.model_root_dir": str(model_dir),
    }
    if use_openvino:
        hint = "THROUGHPUT" if use_throughput else "LATENCY"
        ov_cfg: dict[str, Any] = {
            "inference_num_threads": max(1, ort_threads),
            "performance_hint": hint,
            "enable_cpu_pinning": "YES" if not use_throughput else "NO",
        }
        params["EngineConfig.openvino"] = ov_cfg
    else:
        params["EngineConfig.onnxruntime.intra_op_num_threads"] = ort_threads
        params["EngineConfig.onnxruntime.inter_op_num_threads"] = 1
        params["EngineConfig.onnxruntime.use_cuda"] = False

    for key, filename in (("Det.model_path", det_name), ("Rec.model_path", rec_name)):
        resolved = _resolve_model_file(model_dir, filename)
        if resolved is None:
            raise BackendUnavailableError(
                f"Missing cached RapidOCR asset {filename} in {model_dir}; offline mode forbids downloads."
            )
        params[key] = str(resolved)

    try:
        ocr = RapidOCR(params=params)
    except Exception:
        if not use_openvino or ocr_runtime == "openvino":
            raise
        params["Det.engine_type"] = EngineType.ONNXRUNTIME
        params["Rec.engine_type"] = EngineType.ONNXRUNTIME
        params.pop("EngineConfig.openvino", None)
        params["EngineConfig.onnxruntime.intra_op_num_threads"] = ort_threads
        params["EngineConfig.onnxruntime.inter_op_num_threads"] = 1
        params["EngineConfig.onnxruntime.use_cuda"] = False
        ocr = RapidOCR(params=params)
    return ocr


def _build_default_table_engine(
    model_dir: Path | None,
    ort_threads: int,
) -> Any:
    """Build RapidTable SLANet-plus on ONNX Runtime (OpenVINO rejects its Loop-14 GRU op)."""
    from rapid_table import EngineType, ModelType, RapidTable, RapidTableInput

    if model_dir is None:
        raise BackendUnavailableError(
            "SLANet-plus offline model directory is required; automatic downloads are disabled."
        )
    path = Path(model_dir)
    if path.is_file():
        onnx_path = path
    else:
        onnx_candidates = sorted(path.glob("*.onnx"))
        if not onnx_candidates:
            raise BackendUnavailableError(
                f"Missing cached SLANet-plus ONNX file in {path}; offline mode forbids downloads."
            )
        onnx_path = onnx_candidates[0]
    cfg: dict[str, Any] = {
        "intra_op_num_threads": ort_threads,
        "inter_op_num_threads": 1,
    }
    return RapidTable(
        RapidTableInput(
            model_type=ModelType.SLANETPLUS,
            model_dir_or_path=str(onnx_path),
            engine_type=EngineType.ONNXRUNTIME,
            engine_cfg=cfg,
            use_ocr=False,
        )
    )


def _run_table_engine(
    table_engine: Any,
    crop_bgr: np.ndarray,
    boxes: list[Any],
    txts: list[str],
    scores: list[float],
) -> str:
    """Run RapidTable 3.x without spawning a duplicate OCR engine, or call test fakes."""
    if hasattr(table_engine, "table_structure") and hasattr(table_engine, "table_matcher"):
        from rapid_table.utils import format_ocr_results

        pred_structures, cell_bboxes = table_engine.table_structure([crop_bgr])
        dt_boxes, rec_res = format_ocr_results(
            (np.asarray(boxes), tuple(txts), tuple(scores)),
            crop_bgr.shape[0],
            crop_bgr.shape[1],
        )
        pred_htmls = table_engine.table_matcher(pred_structures, cell_bboxes, [dt_boxes], [rec_res])
        return str(pred_htmls[0]) if pred_htmls else ""
    table_out = table_engine(
        crop_bgr, ocr_results=[(np.asarray(boxes), tuple(txts), tuple(scores))]
    )
    return _extract_table_html(table_out).strip()


def _extract_table_html(table_output: Any) -> str:
    if isinstance(table_output, str):
        return table_output
    pred_htmls = getattr(table_output, "pred_htmls", None)
    if isinstance(pred_htmls, list) and pred_htmls:
        return str(pred_htmls[0])
    pred_html = getattr(table_output, "pred_html", None)
    if isinstance(pred_html, str):
        return pred_html
    if isinstance(pred_html, list) and pred_html:
        return str(pred_html[0])
    if isinstance(table_output, tuple) and table_output:
        return str(table_output[0] or "")
    return ""


def _box_xyxy(poly: Any) -> tuple[float, float, float, float]:
    arr = np.asarray(poly, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        xs = arr[:, 0]
        ys = arr[:, 1]
        return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
    flat = arr.reshape(-1)
    return float(flat[0]), float(flat[1]), float(flat[2]), float(flat[3])


OCRLine = tuple[Any, str, float, tuple[float, float, float, float]]


def _is_uniform_image(rgb: np.ndarray) -> bool:
    """Fast check for completely blank/solid pages to skip wasted inference."""
    if rgb.size == 0:
        return True
    first = rgb.flat[0]
    return bool(np.all(rgb == first))


def _overlap_ratio(
    line_box: tuple[float, float, float, float],
    region_box: tuple[float, float, float, float],
) -> float:
    lx0, ly0, lx1, ly1 = line_box
    rx0, ry0, rx1, ry1 = region_box
    ix0 = max(lx0, rx0)
    iy0 = max(ly0, ry0)
    ix1 = min(lx1, rx1)
    iy1 = min(ly1, ry1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return ((ix1 - ix0) * (iy1 - iy0)) / max(1.0, (lx1 - lx0) * (ly1 - ly0))


def _assign_lines_to_regions(
    regions: list[LayoutRegion],
    boxes: list[Any],
    txts: list[str],
    scores: list[float],
) -> tuple[dict[int, list[OCRLine]], list[OCRLine]]:
    """Assign OCR lines to best-overlapping regions and return any unassigned non-figure lines."""
    eligible = [region for region in regions if region.label != "figure"]
    figures = [region for region in regions if region.label == "figure"]
    assigned: dict[int, list[OCRLine]] = {region.index: [] for region in eligible}
    unassigned: list[OCRLine] = []

    for box, text, score in zip(boxes, txts, scores):
        if not text.strip():
            continue
        line_box = _box_xyxy(box)
        lx0, ly0, lx1, ly1 = line_box
        lcx = 0.5 * (lx0 + lx1)
        lcy = 0.5 * (ly0 + ly1)

        best_region: LayoutRegion | None = None
        best_ratio = 0.0
        for region in eligible:
            ratio = _overlap_ratio(line_box, region.bbox_pixels)
            if ratio > best_ratio:
                best_ratio = ratio
                best_region = region
        if best_region is None or best_ratio < 0.25:
            for region in eligible:
                rx0, ry0, rx1, ry1 = region.bbox_pixels
                if rx0 <= lcx <= rx1 and ry0 <= lcy <= ry1:
                    best_region = region
                    break

        entry: OCRLine = (box, text, float(score), line_box)
        if best_region is not None:
            assigned[best_region.index].append(entry)
            continue

        # Ignore OCR noise inside detected figures/images, but keep all missed real text.
        if any(
            _overlap_ratio(line_box, fig.bbox_pixels) >= 0.5
            or (
                fig.bbox_pixels[0] <= lcx <= fig.bbox_pixels[2]
                and fig.bbox_pixels[1] <= lcy <= fig.bbox_pixels[3]
            )
            for fig in figures
        ):
            continue
        unassigned.append(entry)

    for items in assigned.values():
        items.sort(key=lambda item: (item[3][1], item[3][0]))
    unassigned.sort(key=lambda item: (item[3][1], item[3][0]))
    return assigned, unassigned


def _group_unassigned_lines(lines: list[OCRLine]) -> list[list[OCRLine]]:
    """Cluster vertically adjacent unassigned OCR lines in the same column."""
    if not lines:
        return []
    groups: list[list[OCRLine]] = []
    for line in lines:
        lx0, ly0, lx1, ly1 = line[3]
        lh = max(1.0, ly1 - ly0)
        placed = False
        for group in groups:
            gx0 = min(item[3][0] for item in group)
            gx1 = max(item[3][2] for item in group)
            gy1 = max(item[3][3] for item in group)
            overlap_x = min(gx1, lx1) - max(gx0, lx0)
            min_w = max(1.0, min(gx1 - gx0, lx1 - lx0))
            if overlap_x >= 0.4 * min_w and -lh <= (ly0 - gy1) <= 1.8 * lh:
                group.append(line)
                placed = True
                break
        if not placed:
            groups.append([line])
    return groups


def _insert_block_in_reading_order(
    blocks: list[OCRBlock],
    new_block: OCRBlock,
) -> None:
    """Insert a fallback OCR block into column-aware reading order."""
    nx0, ny0, nx1, ny1 = new_block.bbox_pixels
    nw = max(1.0, nx1 - nx0)

    # Prefer placing directly before the first block in the same column that starts below it.
    best_before: int | None = None
    best_after: int | None = None
    for idx, existing in enumerate(blocks):
        ex0, ey0, ex1, ey1 = existing.bbox_pixels
        overlap_x = min(nx1, ex1) - max(nx0, ex0)
        ew = max(1.0, ex1 - ex0)
        if overlap_x < 0.4 * min(nw, ew):
            continue
        if ny1 <= ey0 + 12.0:
            best_before = idx
            break
        if ey1 <= ny0 + 12.0:
            best_after = idx

    if best_before is not None:
        blocks.insert(best_before, new_block)
    elif best_after is not None:
        blocks.insert(best_after + 1, new_block)
    else:
        blocks.append(new_block)


def _parse_region_blocks(
    page: PageImage,
    regions: list[LayoutRegion],
    assigned: dict[int, list[OCRLine]],
    unassigned: list[OCRLine],
    get_table_engine,
    *,
    enable_tables: bool = True,
) -> list[OCRBlock]:
    blocks: list[OCRBlock] = []
    for region in regions:
        bbox_points = _bbox_px_to_points(region.bbox_pixels, page.render_scale)
        block_id = f"p{page.page_number}_b{region.index}"

        if region.label == "figure":
            blocks.append(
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

        lines = assigned.get(region.index, [])
        txts = [item[1] for item in lines]
        scores = [item[2] for item in lines]
        joined_text = "\n".join(line.strip() for line in txts if line.strip())
        confidence = float(sum(scores) / len(scores)) if scores else float(region.score)

        if region.label == "table":
            table_engine = get_table_engine() if enable_tables else None
            content_html: str | None = None
            if table_engine is not None and lines:
                crop_rgb = _crop_rgb(page.rgb, region.bbox_pixels)
                if crop_rgb is not None and crop_rgb.size > 0:
                    x_off = float(max(0, int(np.floor(region.bbox_pixels[0]))))
                    y_off = float(max(0, int(np.floor(region.bbox_pixels[1]))))
                    crop_bgr = _rgb_to_bgr(crop_rgb)
                    local_boxes = [
                        np.asarray(item[0], dtype=np.float32)
                        - np.array([x_off, y_off], dtype=np.float32)
                        for item in lines
                    ]
                    html = _run_table_engine(
                        table_engine, crop_bgr, local_boxes, txts, scores
                    ).strip()
                    if html:
                        content_html = html
            if content_html:
                content_md = html_table_to_markdown(content_html)
                content_text = html_table_to_text(content_html)
            else:
                content_md = joined_text
                content_text = joined_text
            blocks.append(
                OCRBlock(
                    id=block_id,
                    index=region.index,
                    label="table",
                    bbox_pixels=region.bbox_pixels,
                    bbox_points=bbox_points,
                    confidence=confidence,
                    content_markdown=content_md,
                    content_text=content_text,
                    content_html=content_html,
                    quad_points=region.quad_points,
                )
            )
            continue

        content_md = _format_region_markdown(region, joined_text)
        blocks.append(
            OCRBlock(
                id=block_id,
                index=region.index,
                label=region.label,
                bbox_pixels=region.bbox_pixels,
                bbox_points=bbox_points,
                confidence=confidence,
                content_markdown=content_md,
                content_text=joined_text,
                content_html=None,
                quad_points=region.quad_points,
            )
        )

    # Preserve every non-figure OCR line that layout detection missed.
    for group in _group_unassigned_lines(unassigned):
        group.sort(key=lambda item: (item[3][1], item[3][0]))
        gx0 = min(item[3][0] for item in group)
        gy0 = min(item[3][1] for item in group)
        gx1 = max(item[3][2] for item in group)
        gy1 = max(item[3][3] for item in group)
        bbox_px = (gx0, gy0, gx1, gy1)
        joined_text = "\n".join(item[1].strip() for item in group if item[1].strip())
        if not joined_text:
            continue
        scores = [item[2] for item in group]
        fallback = OCRBlock(
            id="",
            index=0,
            label="text",
            bbox_pixels=bbox_px,
            bbox_points=_bbox_px_to_points(bbox_px, page.render_scale),
            confidence=float(sum(scores) / len(scores)),
            content_markdown=joined_text,
            content_text=joined_text,
            content_html=None,
        )
        _insert_block_in_reading_order(blocks, fallback)

    if unassigned:
        return [
            OCRBlock(
                id=f"p{page.page_number}_b{idx}",
                index=idx,
                label=block.label,
                bbox_pixels=block.bbox_pixels,
                bbox_points=block.bbox_points,
                confidence=block.confidence,
                content_markdown=block.content_markdown,
                content_text=block.content_text,
                content_html=block.content_html,
                quad_points=block.quad_points,
            )
            for idx, block in enumerate(blocks)
        ]
    return blocks


class OnnxOCREngine:
    """CPU-only ONNX OCR recognizer implementing ``Recognizer`` with zero PyTorch imports."""

    def __init__(
        self,
        *,
        layout_model_dir: str | Path,
        ocr_model_dir: str | Path | None = None,
        table_model_dir: str | Path | None = None,
        ocr_workers: int = 0,
        enable_tables: bool = True,
        ocr_rectify: bool = True,
        ocr_tier: str = "small",
        ocr_runtime: str = "auto",
        ocr_precision: str = "fp32",
        layout_detector: OnnxLayoutDetector | None = None,
        ocr_engine: Any | None = None,
        table_engine: Any | None = None,
    ) -> None:
        self.layout_model_dir = Path(layout_model_dir)
        self.ocr_model_dir = Path(ocr_model_dir) if ocr_model_dir is not None else None
        self.table_model_dir = Path(table_model_dir) if table_model_dir is not None else None
        self.ocr_workers = ocr_workers
        self.enable_tables = enable_tables
        self.ocr_rectify = ocr_rectify
        self.ocr_tier = ocr_tier
        self.ocr_runtime = ocr_runtime
        self.ocr_precision = ocr_precision
        self._injected_layout = layout_detector
        self._injected_ocr = ocr_engine
        self._injected_table = table_engine
        self._thread_local = threading.local()
        self._created_lock = threading.Lock()
        self._created_components: list[Any] = []
        self._table_init_failed = False

    def _get_worker_bundle(self, ort_threads: int, *, multi_page: bool = False) -> tuple[Any, Any]:
        bundle = getattr(self._thread_local, "bundle", None)
        if bundle is not None:
            return bundle
        layout = (
            self._injected_layout
            if self._injected_layout is not None
            else OnnxLayoutDetector(
                self.layout_model_dir,
                device="cpu",
                ort_threads=ort_threads,
                ocr_runtime=self.ocr_runtime,
                ocr_precision=self.ocr_precision,
            )
        )
        ocr = (
            self._injected_ocr
            if self._injected_ocr is not None
            else _build_default_rapidocr(
                self.ocr_model_dir,
                ort_threads,
                ocr_tier=self.ocr_tier,
                ocr_runtime=self.ocr_runtime,
                multi_page=multi_page,
            )
        )
        with self._created_lock:
            if self._injected_layout is None:
                self._created_components.append(layout)
            if self._injected_ocr is None:
                self._created_components.append(ocr)
        bundle = (layout, ocr)
        self._thread_local.bundle = bundle
        return bundle

    def _get_table_engine(self, ort_threads: int) -> Any | None:
        if self._injected_table is not None:
            return self._injected_table
        table = getattr(self._thread_local, "table", None)
        if table is not None:
            return table
        if self._table_init_failed:
            return None
        try:
            table = _build_default_table_engine(self.table_model_dir, ort_threads)
        except ImportError:
            self._table_init_failed = True
            return None
        with self._created_lock:
            self._created_components.append(table)
        self._thread_local.table = table
        return table

    def _parse_single_page(
        self, page: PageImage, ort_threads: int, *, multi_page: bool = False
    ) -> OCRPageResult:
        started = time.perf_counter()
        if _is_uniform_image(page.rgb):
            return OCRPageResult(
                page_number=page.page_number,
                blocks=[],
                issues=[],
                engine_name=ENGINE_NAME,
                elapsed_seconds=time.perf_counter() - started,
            )
        layout, ocr = self._get_worker_bundle(ort_threads, multi_page=multi_page)
        if hasattr(layout, "detect_with_warp"):
            regions, warp = layout.detect_with_warp(page.rgb)
            if self.ocr_rectify and warp is not None:
                rectified, corrected_cw, applied_residual = rectify_page_rgb(page.rgb, warp)
                if corrected_cw != 0 or applied_residual != 0.0:
                    page = PageImage(
                        page_number=page.page_number,
                        page_index=page.page_index,
                        width_points=(
                            page.height_points if corrected_cw in (90, 270) else page.width_points
                        ),
                        height_points=(
                            page.width_points if corrected_cw in (90, 270) else page.height_points
                        ),
                        rotation=(page.rotation + corrected_cw) % 360,
                        render_scale=page.render_scale,
                        rgb=rectified,
                    )
                    regions = layout.detect(page.rgb)
        else:
            regions = layout.detect(page.rgb)
        page_bgr = _rgb_to_bgr(page.rgb)
        ocr_out = ocr(page_bgr)
        boxes, txts, scores = _extract_rapidocr_result(ocr_out)
        assigned, unassigned = _assign_lines_to_regions(regions, boxes, txts, scores)
        blocks = _parse_region_blocks(
            page,
            regions,
            assigned,
            unassigned,
            lambda: self._get_table_engine(ort_threads),
            enable_tables=self.enable_tables,
        )
        elapsed = time.perf_counter() - started
        return OCRPageResult(
            page_number=page.page_number,
            blocks=blocks,
            issues=[],
            engine_name=ENGINE_NAME,
            elapsed_seconds=elapsed,
        )

    def parse_pages(self, pages: list[PageImage]) -> list[OCRPageResult]:
        """Recognize all candidate pages with bounded thread-per-page parallelism."""
        if not pages:
            return []
        page_workers, ort_threads = compute_thread_budget(len(pages), self.ocr_workers)
        # Only use OpenVINO THROUGHPUT hint when multiple page workers run concurrently;
        # a single sequential worker is substantially faster and leaner under LATENCY hint.
        use_throughput = page_workers > 1
        if page_workers == 1 or len(pages) == 1:
            return [
                self._parse_single_page(page, ort_threads, multi_page=use_throughput)
                for page in pages
            ]
        with ThreadPoolExecutor(max_workers=page_workers) as executor:
            futures = [
                executor.submit(self._parse_single_page, page, ort_threads, multi_page=True)
                for page in pages
            ]
            return [future.result() for future in futures]

    def close(self) -> None:
        with self._created_lock:
            components, self._created_components = self._created_components, []
        self._thread_local = threading.local()
        for component in components:
            close = getattr(component, "close", None)
            if callable(close):
                close()
