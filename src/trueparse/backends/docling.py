"""Complete upstream Docling pipeline with lossless provider-document export.

The upstream tree is the content authority. It is never flattened into native
line blocks or rejected because OCR differs from a damaged PDF text layer.
"""

import hashlib
import io
import json
import re
from collections import Counter
from importlib.metadata import PackageNotFoundError, version

from ..exceptions import BackendUnavailableError
from ..exporters import provider_view
from ..input import open_pdfium, select_pages, validate_pdf
from ..ir import Document, Issue, Page
from ..result import ParseResult
from ..status import document_status
from .bundles import prepare_pipeline_bundle

ENGINE_VERSION = "2.156.0"
BUNDLE_VERSION = "2.156.0-onnx-en"
BUNDLE_ID = "docling/standard-pdf-full-ocr"


# Weight digests from the reviewed release bundle.
PINNED_WEIGHTS = {
    "docling-project--docling-layout-heron/model.safetensors": "00333a43451945aaf89db8ca9c0a17e75d1537c17db60fdb91aa95f4c7929e0c",
    "docling-project--docling-layout-heron-onnx/model.onnx": "59c81a3a2923042d85034ffc487f8f47e4854117e879aef89b2b9f728fb4922a",
    "docling-project--docling-models/model_artifacts/tableformer/accurate/tableformer_accurate.safetensors": "2a7d6c924b3cd12fb99a09280ca9c33a89c5d60b93253617d2e088c1a40374d9",
    "docling-project--docling-models/model_artifacts/tableformer/fast/tableformer_fast.safetensors": "3119563aab5a7c96fda4d621119b63fd8806272b86c30936d15507616422f718",
    "RapidOcr/ch_ppocr_mobile_v2.0_cls_mobile.onnx": "e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c",
    "RapidOcr/PP-OCRv6_det_small.onnx": "090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f",
    "RapidOcr/PP-OCRv6_rec_small.onnx": "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884",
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
            rapidocr_models=["onnxruntime:en"],
            progress=True,
        )

    return prepare_pipeline_bundle(
        cache_root,
        name="docling",
        bundle_version=BUNDLE_VERSION,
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
        key = (config.tables, config.image_assets, config.docling_language)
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
            backend="onnxruntime",
            lang=[config.docling_language],
            force_full_page_ocr=False,
            replace_broken_text_layer=False,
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

        validate_pdf(source, self.config.max_file_bytes)
        pdf = open_pdfium(source)
        with pdf:
            count = len(pdf)
            selected = select_pages(count, self.config.max_pages, page_numbers)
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
        # Compare numeric coverage against the native layer without modifying either output.
        try:
            from docling_core.types.doc import ContentLayer

            from .native import NativeBackend

            native = NativeBackend(self.config.model_copy(update={"errors": "continue"})).parse(
                source, page_numbers=selected
            )
            number_pattern = re.compile(r"(?<!\w)\d+(?:[.,]\d+)*(?:%|‰)?")
            normalize_pct = re.compile(r"\s+([%‰])")
            audit_layers = {ContentLayer.BODY, ContentLayer.FURNITURE}
            for page in native.document.pages:
                number = page.index + 1
                if page.status == "failed" or number not in output_pages:
                    continue
                native_text = normalize_pct.sub(
                    r"\1",
                    " ".join(word.text for word in page.words if "(cid:" not in word.text),
                )
                upstream_page = number if contiguous else selected.index(number) + 1
                upstream_text = normalize_pct.sub(
                    r"\1",
                    result.document.export_to_text(
                        page_no=upstream_page,
                        included_content_layers=audit_layers,
                    ),
                )
                missing = Counter(number_pattern.findall(native_text)) - Counter(
                    number_pattern.findall(upstream_text)
                )
                if missing:
                    page_issues[number].append(
                        Issue(
                            code="NUMERIC_COVERAGE_GAP",
                            message=f"{sum(missing.values())} numeric tokens in the native text layer were not found in Docling output. Compare the original document.",
                            page_index=page.index,
                        )
                    )
        except Exception:
            document_issues.append(
                Issue(
                    code="COVERAGE_AUDIT_UNAVAILABLE",
                    message="Native numeric coverage could not be compared with Docling output.",
                )
            )
        for error in result.errors:
            number = getattr(error, "page_no", None)
            if not contiguous and isinstance(number, int) and 1 <= number <= len(selected):
                number = selected[number - 1]
            if number in page_issues:
                page_issues[number].append(
                    Issue(
                        code="UPSTREAM_PIPELINE_ERROR",
                        message="Docling reported a conversion error for this page.",
                        page_index=number - 1,
                    )
                )
            else:
                document_issues.append(
                    Issue(
                        code="UPSTREAM_PIPELINE_ERROR",
                        message="Docling reported a document conversion error.",
                    )
                )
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
                    issues=issues + page_issues[number],
                )
            )
        return ParseResult(
            Document(
                provider_schema="docling_document",
                issues=document_issues,
                provider_document=payload,
                source_sha256=hashlib.sha256(source).hexdigest(),
                page_count=count,
                selected_page_numbers=selected,
                status=document_status(pages, document_issues),
                extraction_scope="upstream_document",
                reading_order="provider_defined",
                pages=pages,
                manifest={
                    "engine": "trueparse",
                    "upstream_engine": "docling",
                    "upstream_version": ENGINE_VERSION,
                    "upstream_status": str(result.status),
                    "ocr_policy": "automatic_regions_preserve_text_layer",
                    "ocr_language": self.config.docling_language,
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
    result = provider_view(document, spec.view)
    if spec.view == "text":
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
