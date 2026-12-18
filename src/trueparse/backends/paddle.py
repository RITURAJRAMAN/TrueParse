"""Complete pinned PaddleOCR-VL 1.6 pipeline and provider-document exports."""

import hashlib
import json
import logging
import math
from html.parser import HTMLParser
from importlib.metadata import PackageNotFoundError, version

from ..exceptions import BackendUnavailableError, InputError
from ..ir import Document, Issue, Page
from ..result import ParseResult
from ..status import document_status
from .bundles import prepare_pipeline_bundle
from .paddle_codec import markdown_from_snapshot, omit_image_data, snapshot_result
from .reading_order import OrderedLayoutPredictor

SDK_VERSION = "3.8.0"
BUNDLE_VERSION = "vl1.6-sdk3.8.0"
COMPONENTS = {
    "layout": {
        "repository": "PaddlePaddle/PP-DocLayoutV3_safetensors",
        "revision": "e4f489dc536556fc1be02b973ba06756e0d4a2ac",
    },
    "recognizer": {
        "repository": "PaddlePaddle/PaddleOCR-VL-1.6",
        "revision": "132c45f52c0a26ed5a6b2f6bd8e3985794cc27dd",
    },
}
LOGGER = logging.getLogger(__name__)


# Weight digests from the reviewed release bundle.
PINNED_WEIGHTS = {
    "layout/model.safetensors": "5ea422c6cc5fe759a47e1357c35639b58173508e025a3131cbe4b6ac59e2b85e",
    "recognizer/model.safetensors": "85a479d506a11e724e7285d395c551be69f41dbc16b6342d3cacfb189aed71db",
}


def require_sdk():
    for name in ("paddleocr", "paddlex"):
        try:
            installed = version(name)
        except PackageNotFoundError as error:
            raise BackendUnavailableError(
                "Install the complete pipeline: pip install 'trueparse[paddleocr]'"
            ) from error
        if installed != SDK_VERSION:
            raise BackendUnavailableError(
                f"This adapter requires {name}=={SDK_VERSION}; found {installed}"
            )


def prepare_bundle(cache_root, *, device, offline):
    def download(staging):
        require_sdk()
        from huggingface_hub import snapshot_download

        for name, component in COMPONENTS.items():
            snapshot_download(
                component["repository"],
                revision=component["revision"],
                local_dir=staging / name,
                allow_patterns=[
                    "*.json",
                    "*.safetensors",
                    "*.model",
                    "*.txt",
                    "*.jinja",
                    "*.yml",
                    "*.yaml",
                    "LICENSE*",
                    "README.md",
                ],
            )
        (staging / "components.json").write_text(json.dumps(COMPONENTS, indent=2), encoding="utf-8")

    profile = prepare_pipeline_bundle(
        cache_root,
        name="paddleocr-pipeline",
        components=COMPONENTS,
        bundle_version=BUNDLE_VERSION,
        model_id="paddleocr/full-vl-1.6",
        license_text="Apache-2.0",
        device=device,
        offline=offline,
        download=download,
        pinned_files=PINNED_WEIGHTS,
    )
    require_sdk()
    return profile


class PaddleRuntime:
    def __init__(self, profile):
        require_sdk()
        import torch
        from paddleocr import PaddleOCRVL
        from paddlex.inference import load_pipeline_config

        device = (
            "cuda" if profile.device == "auto" and torch.cuda.is_available() else profile.device
        )
        if device == "auto":
            device = "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise BackendUnavailableError("CUDA requested but unavailable")
        pipeline_config = load_pipeline_config("PaddleOCR-VL-1.6")
        recognition_dtype = "float32"
        if device == "cuda":
            recognition_dtype = (
                "bfloat16" if torch.cuda.is_bf16_supported(including_emulation=False) else "float16"
            )
        pipeline_config["SubModules"]["VLRecognition"]["engine_config"] = {
            "dtype": recognition_dtype,
        }
        self.pipeline = PaddleOCRVL(
            pipeline_version="v1.6",
            engine="transformers",
            device="gpu:0" if device == "cuda" else "cpu",
            layout_detection_model_dir=str(profile.root / "layout"),
            vl_rec_model_dir=str(profile.root / "recognizer"),
            use_queues=False,
            # Upstream defaults suppress recognized margins and footnotes. A
            # document parser must retain those source elements in its exports.
            markdown_ignore_labels=[],
            paddlex_config=pipeline_config,
        )
        internal = self.pipeline.paddlex_pipeline._pipeline
        self.recognition_dtype = recognition_dtype
        internal.layout_det_model = OrderedLayoutPredictor(internal.layout_det_model)

    def close(self):
        self.pipeline.close()
        self.pipeline = None
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class PaddleBackend:
    def __init__(self, config, profile, runtime_cache=None):
        self.config, self.profile, self.runtime_cache = config, profile, runtime_cache

    def parse(self, source, *, page_numbers=None):
        import numpy as np
        import pypdfium2 as pdfium

        if (
            not isinstance(source, bytes)
            or len(source) > self.config.max_file_bytes
            or not source.startswith(b"%PDF-")
        ):
            raise InputError("Input must be PDF bytes within max_file_bytes")
        try:
            pdf = pdfium.PdfDocument(source)
        except Exception as error:
            raise InputError("Cannot open PDF for document pipeline") from error
        runtime = None
        pages, observations = [], []
        try:
            with pdf:
                count = len(pdf)
                if count > self.config.max_pages:
                    raise InputError("Document exceeds max_pages")
                selected = list(range(1, count + 1)) if page_numbers is None else page_numbers
                if (
                    not selected
                    or any(type(n) is not int or n < 1 or n > count for n in selected)
                    or len(set(selected)) != len(selected)
                ):
                    raise InputError("page_numbers must contain unique one-based PDF page numbers")
                selected = sorted(selected)
                runtime = (
                    self.runtime_cache.acquire(
                        "paddleocr_pipeline", lambda: PaddleRuntime(self.profile)
                    )
                    if self.runtime_cache
                    else PaddleRuntime(self.profile)
                )
                for number in selected:
                    LOGGER.info("Paddle document pipeline: source page %s", number)
                    native = pdf[number - 1]
                    width, height = native.get_size()
                    page = Page(
                        index=number - 1,
                        width=width,
                        height=height,
                        rotation=native.get_rotation(),
                        coordinate_space="provider_defined",
                    )
                    try:
                        scale = min(
                            2.0, math.sqrt(self.config.render_max_pixels / max(1, width * height))
                        )
                        bitmap = native.render(scale=scale)
                        try:
                            with bitmap.to_pil().convert("RGB") as image:
                                pixels = np.asarray(image)[:, :, ::-1].copy()
                        finally:
                            bitmap.close()
                        results = list(runtime.pipeline.predict(pixels))
                        if len(results) != 1:
                            raise ValueError("Expected exactly one pipeline page result")
                        snapshot = snapshot_result(results[0])
                        if self.config.image_assets != "embedded":
                            snapshot = omit_image_data(snapshot)
                        observations.append(
                            {
                                "page_number": number,
                                "source_width_points": width,
                                "source_height_points": height,
                                "coordinate_space": "rendered_pixels_top_left",
                                "render_scale": scale,
                                "document": snapshot,
                            }
                        )
                        page.status = "partial"
                        page.issues.append(
                            Issue(
                                code="MODEL_COVERAGE_UNVERIFIED",
                                message="Complete pipeline output retained; semantic accuracy is not certified.",
                                page_index=page.index,
                            )
                        )
                    except Exception as error:
                        page.status = "failed"
                        page.issues.append(
                            Issue(
                                code="PAGE_EXTRACTION_FAILED",
                                message=f"Paddle pipeline failed ({type(error).__name__}): {error}",
                                page_index=page.index,
                            )
                        )
                    finally:
                        native.close()
                    pages.append(page)
        finally:
            if runtime is not None and self.runtime_cache is None:
                runtime.close()
        return ParseResult(
            Document(
                schema_version="0.3.0",
                provider_schema="paddleocr_vl",
                provider_document={
                    "pipeline_version": "v1.6",
                    "sdk_version": SDK_VERSION,
                    "pages": observations,
                },
                source_sha256=hashlib.sha256(source).hexdigest(),
                page_count=count,
                selected_page_numbers=selected,
                status=document_status(pages),
                extraction_scope="upstream_document",
                reading_order="provider_defined",
                pages=pages,
                manifest={
                    "engine": "trueparse",
                    "upstream_engine": "paddleocr",
                    "upstream_version": SDK_VERSION,
                    "reading_order_adapter": "same_column_precedence_v1",
                    "recognition_dtype": runtime.recognition_dtype,
                    "image_assets": self.config.image_assets,
                    "config": self.config.model_dump_json(),
                },
            )
        )


class _PlainText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)

    def handle_endtag(self, tag):
        if tag in {"td", "th"}:
            self.parts.append("\t")
        elif tag in {"tr", "p", "div"}:
            self.parts.append("\n")


def render_provider(document, spec):
    if spec.format == "json" and spec.view in {None, "layout"}:
        return document.model_dump_json(indent=2) + "\n"
    observations = document.provider_document["pages"]
    if spec.format == "markdown":
        text = "\n\n".join(
            markdown_from_snapshot(
                page["document"], embed_images=document.manifest.get("image_assets") == "embedded"
            )
            for page in observations
        )
        return (
            text.replace("<!-- image -->", "")
            if document.manifest.get("image_assets") == "off"
            else text
        )
    result = {
        "schema_version": document.schema_version,
        "view": spec.view,
        "source_sha256": document.source_sha256,
        "status": document.status,
        "page_count": document.page_count,
        "selected_page_numbers": document.selected_page_numbers,
        "provider_schema": document.provider_schema,
        "manifest": document.manifest,
    }
    if spec.view == "structured":
        result["document"] = document.provider_document
        result["pages"] = [
            {"index": p.index, "status": p.status, "issues": [i.model_dump() for i in p.issues]}
            for p in document.pages
        ]
        result["omissions"] = []
    else:
        text_by_page = {}
        for page in observations:
            payload = page["document"]["result"]
            ignored = set(payload["model_settings"].get("markdown_ignore_labels", []))
            blocks = []
            for block in payload["parsing_res_list"]:
                if block["block_label"] in ignored:
                    continue
                if block["block_label"] == "table":
                    reader = _PlainText()
                    reader.feed(block["block_content"])
                    blocks.append("".join(reader.parts))
                else:
                    blocks.append(block["block_content"])
            text_by_page[page["page_number"]] = "\n\n".join(blocks)
        result["pages"] = [
            {
                "index": p.index,
                "status": p.status,
                "issues": [i.model_dump() for i in p.issues],
                "text": text_by_page.get(p.index + 1, ""),
            }
            for p in document.pages
        ]
        result["omissions"] = ["geometry", "document_hierarchy", "table_topology", "images"]
    return json.dumps(result, ensure_ascii=False, indent=2) + "\n"
