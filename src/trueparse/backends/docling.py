"""Complete upstream Docling pipeline with lossless provider-document export.

The upstream tree is the content authority. It is never flattened into native
line blocks or rejected because OCR differs from a damaged PDF text layer.
"""

import hashlib
import io
import json
from importlib.metadata import PackageNotFoundError, version

from ..exceptions import BackendUnavailableError, InputError
from ..ir import Document, Issue, Page
from ..result import ParseResult
from .bundles import prepare_pipeline_bundle

ENGINE_VERSION = "2.156.0"
BUNDLE_ID = "docling/standard-pdf-full-ocr"


# Weight digests from the reviewed release bundle.
PINNED_WEIGHTS = {
    "docling-project--docling-layout-heron/model.safetensors": "00333a43451945aaf89db8ca9c0a17e75d1537c17db60fdb91aa95f4c7929e0c",
    "docling-project--docling-layout-heron-onnx/model.onnx": "59c81a3a2923042d85034ffc487f8f47e4854117e879aef89b2b9f728fb4922a",
    "docling-project--docling-models/model_artifacts/tableformer/accurate/tableformer_accurate.safetensors": "2a7d6c924b3cd12fb99a09280ca9c33a89c5d60b93253617d2e088c1a40374d9",
    "docling-project--docling-models/model_artifacts/tableformer/fast/tableformer_fast.safetensors": "3119563aab5a7c96fda4d621119b63fd8806272b86c30936d15507616422f718",
    "RapidOcr/ch_ppocr_mobile_v2.0_cls_mobile.pth": "bfe13860824b3365c0c7f7ccfcddc8ff11645c60051739ff18bc9913f60c98e1",
    "RapidOcr/PP-OCRv6_det_small.pth": "fbdc74c97ea7b770ab22cbdc1bba01a52bdf1975efcf3442057356d622b05d54",
    "RapidOcr/PP-OCRv6_rec_small.pth": "0107b2ad694ccc9b1db7cf9ed3ffbc93d1795d9e08d9cf823127243a87bce516",
}


def require_docling():
    try:
        installed = version("docling")
    except PackageNotFoundError as error:
        raise BackendUnavailableError(
            "Install the complete pipeline: pip install 'trueparse[docling]'"
        ) from error
    if installed != ENGINE_VERSION:
        raise BackendUnavailableError(
            f"This adapter requires docling=={ENGINE_VERSION}; found {installed}"
        )


def prepare_bundle(cache_root, *, device, offline):
    require_docling()

    def download(staging):
        from docling.utils.model_downloader import download_models

        download_models(
            output_dir=staging,
            with_layout=True,
            with_tableformer=True,
            with_code_formula=False,
            with_picture_classifier=False,
            with_rapidocr=True,
            rapidocr_models=["torch:ch"],
            progress=True,
        )

    return prepare_pipeline_bundle(
        cache_root,
        name="docling",
        bundle_version=ENGINE_VERSION,
        model_id=BUNDLE_ID,
        license_text="See upstream component licenses; bundle contains multiple models",
        device=device,
        offline=offline,
        download=download,
        pinned_files=PINNED_WEIGHTS,
    )


class DoclingRuntime:
    def __init__(self, profile):
        require_docling()
        self.profile = profile
        self.converter = None
        self.options_key = None

    def get_converter(self, config):
        key = (config.tables, config.image_assets)
        if self.converter is not None and key == self.options_key:
            return self.converter
        if self.converter is not None:
            self.close()
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
        from docling.document_converter import DocumentConverter, PdfFormatOption

        options = PdfPipelineOptions(artifacts_path=self.profile.root)
        options.accelerator_options.device = self.profile.device
        options.do_table_structure = config.tables != "off"
        options.ocr_options = RapidOcrOptions(
            backend="torch", force_full_page_ocr=True, replace_broken_text_layer=True
        )
        options.generate_picture_images = config.image_assets == "embedded"
        options.images_scale = 2
        options.heading_hierarchy_options.enabled = True
        self.converter = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
        )
        self.options_key = key
        return self.converter

    def close(self):
        self.converter = None
        self.options_key = None
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def remap_page_numbers(payload, mapping):
    """Restore original PDF page numbers after a noncontiguous page selection."""

    def visit(value):
        if isinstance(value, dict):
            if isinstance(value.get("page_no"), int):
                value["page_no"] = mapping[value["page_no"]]
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    pages = payload["pages"]
    visit(payload)
    payload["pages"] = {str(mapping[int(key)]): value for key, value in pages.items()}


class DoclingBackend:
    def __init__(self, config, profile, runtime_cache=None):
        self.config, self.profile, self.runtime_cache = config, profile, runtime_cache

    def parse(self, source, *, page_numbers=None):
        import pypdfium2 as pdfium
        from docling_core.types.io import DocumentStream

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
            dimensions = {}
            for number in selected:
                page = pdf[number - 1]
                try:
                    dimensions[number] = (*page.get_size(), page.get_rotation())
                finally:
                    page.close()
            contiguous = selected == list(range(selected[0], selected[-1] + 1))
            if contiguous:
                content, page_range = source, (selected[0], selected[-1])
            else:
                stream = io.BytesIO()
                with pdfium.PdfDocument.new() as subset:
                    subset.import_pages(pdf, [number - 1 for number in selected])
                    subset.save(stream)
                content, page_range = stream.getvalue(), (1, len(selected))
        runtime = (
            self.runtime_cache.acquire("docling", lambda: DoclingRuntime(self.profile))
            if self.runtime_cache
            else DoclingRuntime(self.profile)
        )
        try:
            result = runtime.get_converter(self.config).convert(
                DocumentStream(name="document.pdf", stream=io.BytesIO(content)),
                page_range=page_range,
                raises_on_error=False,
            )
            payload = result.document.export_to_dict()
        finally:
            if self.runtime_cache is None:
                runtime.close()
        if not contiguous:
            remap_page_numbers(payload, dict(enumerate(selected, start=1)))
        output_pages = {int(key) for key in payload.get("pages", {})}
        document_issues = []
        page_issues = {number: [] for number in selected}
        for error in result.errors:
            number = getattr(error, "page_no", None)
            if not contiguous and isinstance(number, int) and 1 <= number <= len(selected):
                number = selected[number - 1]
            if number in page_issues:
                page_issues[number].append(
                    Issue(code="UPSTREAM_PIPELINE_ERROR", message=str(error), page_index=number - 1)
                )
            else:
                document_issues.append(Issue(code="UPSTREAM_PIPELINE_ERROR", message=str(error)))
        pages = []
        for number in selected:
            present = number in output_pages
            issues = [
                Issue(
                    code="MODEL_COVERAGE_UNVERIFIED" if present else "PAGE_EXTRACTION_FAILED",
                    message="Upstream output retained; semantic accuracy is not certified."
                    if present
                    else "Upstream pipeline returned no page.",
                    page_index=number - 1,
                )
            ]
            size = payload.get("pages", {}).get(str(number), {}).get("size", {})
            pages.append(
                Page(
                    index=number - 1,
                    width=size.get("width", dimensions[number][0]),
                    height=size.get("height", dimensions[number][1]),
                    rotation=dimensions[number][2],
                    coordinate_space="provider_defined",
                    status="partial" if present else "failed",
                    issues=issues + page_issues[number],
                )
            )
        return ParseResult(
            Document(
                schema_version="0.3.0",
                provider_schema="docling_document",
                issues=document_issues,
                provider_document=payload,
                source_sha256=hashlib.sha256(source).hexdigest(),
                page_count=count,
                selected_page_numbers=selected,
                status="partial" if output_pages else "failed",
                extraction_scope="upstream_document",
                reading_order="provider_defined",
                pages=pages,
                manifest={
                    "engine": "trueparse",
                    "upstream_engine": "docling",
                    "upstream_version": ENGINE_VERSION,
                    "upstream_status": str(result.status),
                    "ocr_policy": "full_page",
                    "image_assets": self.config.image_assets,
                    "backend_input_sha256": hashlib.sha256(content).hexdigest(),
                    "config": self.config.model_dump_json(),
                },
            )
        )


def render_provider(document, spec):
    """Render from the upstream graph, not a cached Markdown string."""
    if spec.format == "json" and spec.view in {None, "layout"}:
        return document.model_dump_json(indent=2) + "\n"
    try:
        from docling_core.types.doc import DoclingDocument, ImageRefMode
    except ImportError as error:
        raise BackendUnavailableError("Rendering this document requires docling-core") from error
    upstream = DoclingDocument.model_validate(document.provider_document)
    if spec.format == "markdown":
        embedded = document.manifest.get("image_assets") == "embedded"
        return upstream.export_to_markdown(
            image_mode=ImageRefMode.EMBEDDED if embedded else ImageRefMode.PLACEHOLDER,
            image_placeholder=""
            if document.manifest.get("image_assets") == "off"
            else "<!-- image -->",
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
        "issues": [issue.model_dump() for issue in document.issues],
    }
    if spec.view == "structured":
        result["document"] = document.provider_document
        result["pages"] = [
            {"index": p.index, "status": p.status, "issues": [i.model_dump() for i in p.issues]}
            for p in document.pages
        ]
        result["omissions"] = []
    else:
        result["pages"] = [
            {
                "index": p.index,
                "status": p.status,
                "issues": [i.model_dump() for i in p.issues],
                "text": upstream.export_to_text(page_no=p.index + 1),
            }
            for p in document.pages
        ]
        result["omissions"] = ["geometry", "document_hierarchy", "table_topology", "images"]
    return json.dumps(result, ensure_ascii=False, indent=2) + "\n"
