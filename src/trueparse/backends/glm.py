"""Complete local GLM SDK pipeline with explicit, provider-preserving fallback."""

import base64
import hashlib
import io
import json
import logging
import math
from importlib.metadata import PackageNotFoundError, version

from ..config import ExportSpec
from ..exceptions import BackendUnavailableError, InputError
from ..ir import Document, Issue, Page
from ..result import ParseResult
from ..status import document_status
from .bundles import prepare_pipeline_bundle
from .coverage import suspected_omissions
from .glm_codec import markdown_from_snapshot, snapshot_result
from .glm_local import LocalGLMClient, OrderedGLMLayout

LOGGER = logging.getLogger(__name__)
SDK_VERSION = "0.1.5"
BUNDLE_VERSION = "sdk0.1.5-local"
COMPONENTS = {
    "layout": {
        "repository": "PaddlePaddle/PP-DocLayoutV3_safetensors",
        "revision": "e4f489dc536556fc1be02b973ba06756e0d4a2ac",
    },
    "recognizer": {
        "repository": "zai-org/GLM-OCR",
        "revision": "2e85a62840ccac27daa451df36c736c4636b8628",
    },
}


# Weight digests from the reviewed release bundle.
PINNED_WEIGHTS = {
    "layout/model.safetensors": "5ea422c6cc5fe759a47e1357c35639b58173508e025a3131cbe4b6ac59e2b85e",
    "recognizer/model.safetensors": "a16eb0de98d199293371c560f95f83130d2a2c9612449df16839f08ff9498815",
}


def require_sdk():
    try:
        installed = version("glmocr")
    except PackageNotFoundError as error:
        raise BackendUnavailableError(
            "Install the complete pipeline: pip install 'trueparse[glmocr]'"
        ) from error
    if installed != SDK_VERSION:
        raise BackendUnavailableError(
            f"This adapter requires glmocr=={SDK_VERSION}; found {installed}"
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
        name="glmocr-pipeline",
        components=COMPONENTS,
        bundle_version=BUNDLE_VERSION,
        model_id="glmocr/full-sdk-local",
        license_text="Apache-2.0 (SDK/layout); MIT (GLM weights)",
        device=device,
        offline=offline,
        download=download,
        pinned_files=PINNED_WEIGHTS,
    )
    require_sdk()
    return profile


class GLMRuntime:
    def __init__(self, profile):
        self.profile = profile
        self.pipeline = self.client = None

    def start(self):
        if self.pipeline is not None:
            return
        require_sdk()
        from glmocr.config import load_config
        from glmocr.layout import PPDocLayoutDetector
        from glmocr.pipeline import Pipeline

        config = load_config().pipeline
        config.maas.enabled = False
        config.layout.model_dir = str(self.profile.root / "layout")
        config.layout.device = "cpu"
        config.max_workers, config.page_maxsize, config.region_maxsize = 1, 2, 64
        config.page_loader.max_pixels = 8_000_000
        self.client = LocalGLMClient(self.profile.root / "recognizer", device=self.profile.device)
        self.pipeline = Pipeline(
            config, layout_detector=OrderedGLMLayout(PPDocLayoutDetector(config.layout))
        )
        self.pipeline.ocr_client = self.client
        try:
            self.pipeline.start()
        except Exception:
            self.close()
            raise

    def parse_image(self, image):
        self.start()
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        uri = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        try:
            outputs = list(
                self.pipeline.process(
                    {
                        "messages": [
                            {
                                "role": "user",
                                "content": [{"type": "image_url", "image_url": {"url": uri}}],
                            }
                        ]
                    }
                )
            )
            if len(outputs) != 1:
                raise ValueError("Expected one GLM pipeline result")
            return (
                snapshot_result(outputs[0]),
                self.client.calls.copy(),
                self.client.failures.copy(),
            )
        finally:
            self.client.calls.clear()
            self.client.failures.clear()

    def close(self):
        pipeline, self.pipeline = self.pipeline, None
        if pipeline is not None:
            pipeline.stop()
        self.client = None


def choose_page(primary, fallback, native_page):
    """Select a whole document observation; never splice guessed text into a table."""
    primary_gaps = (
        suspected_omissions(native_page, ParseResult(primary).render(ExportSpec(format="markdown")))
        if native_page
        else []
    )
    fallback_gaps = (
        suspected_omissions(
            native_page, ParseResult(fallback).render(ExportSpec(format="markdown"))
        )
        if native_page
        else []
    )
    primary_errors = sum(
        i.code in {"PAGE_EXTRACTION_FAILED", "MODEL_REGION_INCOMPLETE", "MODEL_REGION_FAILED"}
        for p in primary.pages
        for i in p.issues
    )
    fallback_errors = sum(
        i.code in {"PAGE_EXTRACTION_FAILED", "UPSTREAM_PIPELINE_ERROR"}
        for p in fallback.pages
        for i in p.issues
    )
    fallback_errors += sum(i.code == "UPSTREAM_PIPELINE_ERROR" for i in fallback.issues)
    use_fallback = (
        fallback.status != "failed"
        and fallback_errors == 0
        and len(fallback_gaps) <= len(primary_gaps)
        and (primary_errors > 0 or len(fallback_gaps) < len(primary_gaps))
    )
    return (fallback if use_fallback else primary), {
        "fallback_selected": use_fallback,
        "primary_omissions": primary_gaps,
        "fallback_omissions": fallback_gaps,
        "primary_errors": primary_errors,
        "fallback_errors": fallback_errors,
    }


class GLMBackend:
    def __init__(self, config, profile, fallback_profile, runtime_cache):
        self.config, self.profile, self.fallback_profile, self.cache = (
            config,
            profile,
            fallback_profile,
            runtime_cache,
        )

    def parse(self, source, *, page_numbers=None):
        import pypdfium2 as pdfium

        from .docling import DoclingBackend
        from .native import NativeBackend

        if (
            not isinstance(source, bytes)
            or len(source) > self.config.max_file_bytes
            or not source.startswith(b"%PDF-")
        ):
            raise InputError("Input must be PDF bytes within max_file_bytes")
        digest = hashlib.sha256(source).hexdigest()
        try:
            pdf = pdfium.PdfDocument(source)
        except Exception as error:
            raise InputError("Cannot open PDF for document pipeline") from error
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
            native_error = None
            try:
                native_result = NativeBackend(
                    self.config.model_copy(update={"errors": "continue"})
                ).parse(source, page_numbers=selected)
                native_pages = {page.index: page for page in native_result.document.pages}
            except Exception as error:
                native_pages = {}
                native_error = type(error).__name__
            runtime = self.cache.acquire("glmocr_pipeline", lambda: GLMRuntime(self.profile))
            pages, entries = [], []
            for number in selected:
                LOGGER.info("GLM document pipeline: source page %s", number)
                old_fallback = self.cache.entries.pop("docling", None)
                if old_fallback:
                    old_fallback.close()
                native = None
                page = Page(
                    index=number - 1,
                    width=0,
                    height=0,
                    rotation=0,
                    coordinate_space="provider_defined",
                    status="partial",
                    issues=[
                        Issue(
                            code="MODEL_COVERAGE_UNVERIFIED",
                            message="Semantic accuracy is not certified.",
                            page_index=number - 1,
                        )
                    ],
                )
                if native_error:
                    page.issues.append(
                        Issue(
                            code="COVERAGE_AUDIT_UNAVAILABLE",
                            message=f"Native evidence unavailable ({native_error}).",
                            page_index=page.index,
                        )
                    )
                observations = []
                try:
                    native = pdf[number - 1]
                    width, height = native.get_size()
                    page.width, page.height, page.rotation = width, height, native.get_rotation()
                    scale = min(
                        200 / 72, math.sqrt(self.config.render_max_pixels / max(1, width * height))
                    )
                    bitmap = native.render(scale=scale)
                    try:
                        image = bitmap.to_pil().copy()
                    finally:
                        bitmap.close()
                    try:
                        snapshot, calls, failures = runtime.parse_image(image)
                    finally:
                        image.close()
                    if self.config.image_assets != "embedded":
                        for asset in snapshot["images"].values():
                            asset["data_uri"] = None
                    observations.append(
                        {
                            "page_number": number,
                            "coordinate_space": "normalized_0_1000",
                            "document": snapshot,
                            "recognition_calls": calls,
                            "recognition_failures": failures,
                        }
                    )
                    page.issues.extend(
                        Issue(
                            code="MODEL_REGION_INCOMPLETE"
                            if failure.get("truncated")
                            else "MODEL_REGION_FAILED",
                            message=failure["error"],
                            page_index=page.index,
                        )
                        for failure in failures
                    )
                except Exception as error:
                    page.status = "failed"
                    page.issues.append(
                        Issue(
                            code="PAGE_EXTRACTION_FAILED",
                            message=f"GLM pipeline failed ({type(error).__name__}): {error}",
                            page_index=page.index,
                        )
                    )
                finally:
                    if native is not None:
                        native.close()
                primary = Document(
                    schema_version="0.3.0",
                    provider_schema="glmocr_sdk",
                    provider_document={"sdk_version": SDK_VERSION, "pages": observations},
                    source_sha256=digest,
                    page_count=count,
                    selected_page_numbers=[number],
                    status=page.status,
                    extraction_scope="upstream_document",
                    reading_order="provider_defined",
                    pages=[page],
                    manifest={
                        "upstream_engine": "glmocr",
                        "upstream_version": SDK_VERSION,
                        "transport": "in_process",
                        "image_assets": self.config.image_assets,
                    },
                )
                evidence = native_pages.get(number - 1)
                gaps = (
                    suspected_omissions(
                        evidence, ParseResult(primary).render(ExportSpec(format="markdown"))
                    )
                    if evidence and observations
                    else []
                )
                if gaps:
                    page.issues.append(
                        Issue(
                            code="CONTENT_COVERAGE_GAP",
                            message=f"{len(gaps)} substantial native text regions may be missing; evidence retained.",
                            page_index=page.index,
                        )
                    )
                needs_fallback = bool(gaps) or any(
                    i.code
                    in {"PAGE_EXTRACTION_FAILED", "MODEL_REGION_INCOMPLETE", "MODEL_REGION_FAILED"}
                    for i in page.issues
                )
                alternatives, choice, selection = (
                    [],
                    primary,
                    {"fallback_selected": False, "primary_omissions": gaps},
                )
                if needs_fallback:
                    runtime.close()
                    LOGGER.info("GLM page %s: evaluating a whole-page local fallback", number)
                    try:
                        fallback = (
                            DoclingBackend(self.config, self.fallback_profile, self.cache)
                            .parse(source, page_numbers=[number])
                            .document
                        )
                        choice, selection = choose_page(primary, fallback, evidence)
                        alternatives = [
                            (primary if choice is fallback else fallback).model_dump(mode="json")
                        ]
                    except Exception as error:
                        page.issues.append(
                            Issue(
                                code="FALLBACK_FAILED",
                                message=f"Local fallback failed ({type(error).__name__}): {error}",
                                page_index=page.index,
                            )
                        )
                if selection["fallback_selected"]:
                    choice.pages[0].issues.append(
                        Issue(
                            code="FALLBACK_SELECTED",
                            message="Local document pipeline selected after primary coverage/recognition checks; original observation retained.",
                            page_index=number - 1,
                        )
                    )
                pages.extend(choice.pages)
                entries.append(
                    {
                        "page_number": number,
                        "selected_document": choice.model_dump(mode="json"),
                        "alternatives": alternatives,
                        "selection_evidence": selection,
                    }
                )
        return ParseResult(
            Document(
                schema_version="0.3.0",
                provider_schema="document_collection",
                provider_document={"primary_mode": "glmocr", "pages": entries},
                source_sha256=digest,
                page_count=count,
                selected_page_numbers=selected,
                status=document_status(pages),
                extraction_scope="upstream_document",
                reading_order="provider_defined",
                pages=pages,
                manifest={
                    "upstream_engine": "glmocr",
                    "upstream_version": SDK_VERSION,
                    "transport": "in_process",
                    "image_assets": self.config.image_assets,
                    "config": self.config.model_dump_json(),
                },
            )
        )


def render_provider(document, spec):
    if spec.format == "json" and spec.view in {None, "layout"}:
        return document.model_dump_json(indent=2) + "\n"
    observations = document.provider_document["pages"]
    if spec.format == "markdown":
        return "\n\n".join(
            markdown_from_snapshot(
                page["document"],
                embed_images=document.manifest.get("image_assets") == "embedded",
                omit_images=document.manifest.get("image_assets") != "embedded",
            )
            for page in observations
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
        result.update(document=document.provider_document, omissions=[])
    else:
        from .paddle import _PlainText

        text_by_page = {}
        for observation in observations:
            parts = []
            for regions in observation["document"]["json_result"]:
                for region in regions:
                    if region["label"] == "image":
                        continue
                    reader = _PlainText()
                    reader.feed(region.get("content") or "")
                    parts.append("".join(reader.parts))
            text_by_page[observation["page_number"]] = "\n\n".join(parts)
        result["pages"] = [
            {
                "index": p.index,
                "status": p.status,
                "issues": [i.model_dump() for i in p.issues],
                "text": text_by_page.get(p.index + 1, ""),
            }
            for p in document.pages
        ]
        result["omissions"] = ["geometry", "table_topology", "images"]
    return json.dumps(result, ensure_ascii=False, indent=2) + "\n"
