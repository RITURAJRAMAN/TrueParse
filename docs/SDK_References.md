# TrueParse v2 Python SDK

## Install and parse

From the checkout, run `pip install .` for native parsing or
`pip install ".[glmocr]"`, `pip install ".[paddleocr]"`, `pip install ".[zeroocr]"`,
or `pip install ".[docling]"` for the corresponding mode.

```python
from trueparse import ExportSpec, Parser

with Parser() as parser:
    result = parser.parse("report.pdf", page_numbers=[1, 3])
    print(result.document.status)
    print(result.render(ExportSpec(format="markdown")))
    result.export(ExportSpec(view="structured"), "report.json")
```

| Interface | Behavior |
| --- | --- |
| `Parser(config=None, *, device="auto", cache_dir=None, offline=False)` | Reuse a parser across calls; close it or use a context manager |
| `parse(source, *, mode="native", page_numbers=None)` | Accepts a path or PDF bytes; page numbers are one-based |
| `parse_many(sources, *, mode="native")` | Yields results or handled input/I/O exceptions in input order |
| `parse_many(sources, workers=4, ordered=False)` | Uses a bounded spawn-based process pool for native documents and yields completed work as it becomes available |
| `iter_pages(source, *, page_numbers=None)` | Streams native page records from one PDF open. Call `close()` on early exit. In strict mode, an incomplete page raises `PartialResultError` with a single-page result. Repeated margins and table continuation require a full parse |
| `result.document` | Typed document, page records, issues, and extraction evidence |
| `result.status`, `result.issues` | Document status and combined document and page diagnostics |
| `result.coverage` | Extraction scope and one-based requested, complete, partial, failed and missing page numbers |
| `result.statistics` | Counts by severity and elapsed parse seconds. Timing is local to a parser call and is absent after reloading JSON |
| `result.provenance` | Source SHA-256, provider schema and backend manifest |
| `result.render(spec=None)` | Returns a string; defaults to layout JSON |
| `result.export(spec, destination)` | Writes the requested output and returns its path |

Models are selected on each call. For example, use `parser.parse("scan.pdf",
mode="paddleocr")` after installing the Paddle extra. Native uses no weights.
Model presets download their weights on first use; use `trueparse prepare MODE`
and then `Parser(offline=True)` for a prepared offline cache.

Docling uses pinned RapidOCR ONNX models and preserves usable PDF
text layers. Run `trueparse prepare docling` again after upgrading from a
Torch-based bundle. Docling can omit content such as chart labels, so inspect
its page issues and compare output with native extraction for critical data.
Use `trueparse prepare MODE --no-xet` to switch Hugging Face downloads to
standard HTTPS. Authentication can be configured with the `HF_TOKEN`
environment variable or Hugging Face CLI login.

`mode="auto"` starts with native extraction. It attempts OCR on failed pages,
pages with unmapped glyphs, and image or graphics pages with little native text.
It only uses a locally prepared Docling bundle. Prepare it with
`trueparse prepare docling`. OCR may replace a page when it recovers usable text
from a page with no usable native text. Pages with usable native text keep
their native layout and retain OCR output as an alternative for review.
Layout JSON preserves both observations. Unresolved coverage remains partial. The service applies its
existing worker timeout to the whole job.

Parallel batches use independent native worker processes and keep at most
`workers` submitted documents in flight. Close the batch iterator to cancel
queued work and wait for active calls to release their resources. Scripts that
use multiprocessing should start batches under `if __name__ == "__main__"`.

## Parse configuration

Pass `ParseConfig(...)` to `Parser`, or send its fields as HTTP `options`.
Unknown fields are rejected; the HTTP server can impose stricter limits.

| Field | Default | Meaning |
| --- | --- | --- |
| `max_file_bytes` | 32 MiB | Maximum input size in bytes |
| `max_pages` | 500 | Maximum source PDF pages |
| `errors` | `continue` | Use `strict` to raise on incomplete results |
| `tables` | `ruled` | Native table strategy. Use `auto` to also detect aligned borderless label-and-value rows. GLM and Paddle reject `off` |
| `table_headers` | `conservative` | Native header inference; use `off` to disable it |
| `render_max_pixels` | 8,000,000 | Pixel budget for model paths that render pages directly |
| `image_assets` | `metadata` | `off`, `metadata`, or `embedded` |
| `auto_ocr_max_pages` | 8 | Maximum page-level OCR attempts per automatic parse. Use 0 for native analysis only |
| `docling_language` | `en` | RapidOCR language for Docling and automatic OCR. Supports `en` and `ch` |

Review page issues on partial results. In strict local mode, catch
`trueparse.exceptions.PartialResultError` and inspect its `result`.

The removed options `vision_mode`, `vision_max_tokens` and
`vision_region_timeout` are rejected on new requests. Omit them. Existing
queued jobs with the old default values remain readable.

## Output selection

| Request | Output |
| --- | --- |
| `ExportSpec()` or `ExportSpec(view="layout")` | Full layout JSON and extraction evidence |
| `ExportSpec(view="structured")` | Ordered structure or preserved provider document |
| `ExportSpec(view="text")` | Text in JSON |
| `ExportSpec(format="markdown")` | Markdown; omit the JSON view |
| `ExportSpec(format="text")` | Plain text |
| `ExportSpec(format="jsonl")` | One JSON text record per page |
| `ExportSpec(format="html")` | Escaped HTML with native table spans |
| `ExportSpec(format="csv", table_id=...)` | One native table. Values that could be interpreted as spreadsheet formulas receive a leading apostrophe |
| `ExportSpec(format="xlsx", table_id=...)` | Native tables as worksheets with merged cells and literal text. Install `trueparse[xlsx]` and use `result.export()` |

No file is created by `parse` or `render`. To regenerate Markdown from saved layout
JSON, validate it with `trueparse.ir.Document.model_validate_json(...)`, then wrap
the document in `ParseResult` and render. Provider outputs require their respective
serialization dependencies.

### Document envelope

| Field | How to use it |
| --- | --- |
| `status`, `issues`, `pages[].issues` | Distinguish complete, partial, or failed extraction and inspect diagnostics |
| `source_sha256`, `page_count`, `selected_page_numbers` | Identify the original input and confirm the one-based page selection |
| `schema_version` | All modes emit 0.4.0. Loading older layout JSON upgrades the envelope and fills in severity while preserving recorded status |
| `provider_schema`, `provider_document` | Identify and preserve the upstream document structure when present |
| `manifest` | Inspect the mode, backend, and available provenance |

Page records use zero-based `index` even though the parser accepts one-based
page selections. Use the reported coordinate space rather than assuming all
providers emit the same geometry. The text JSON view omits structure and is not
intended for reconstructing Markdown.

Native table records can link to a preceding table via `continues_table_id`
when adjacent grids have matching inferred headers and page-edge alignment.
Each page retains its own cells. Repeated margin text is marked in layout and
structured JSON. Use `ExportSpec(view="text", include_repeated_margins=False)`
to omit it from text JSON, or the same option with `format="markdown"`.
Native reading order uses dominant right-to-left script direction for column
ordering. Mixed-script character ordering depends on the underlying extraction.

Native layout JSON preserves MediaBox text. Where the CropBox differs, the
page reports `crop_bbox` and words report `crop_visibility`. A word inside
the box may still be hidden by rendering operations. Native extraction flags
non-painting glyphs and retains them as possible OCR evidence. Treat extracted
text as sensitive even when the rendered PDF appears redacted. Password-protected
PDFs that cannot open using an empty password raise `EncryptedDocumentError`.

### Issue severity

Read `issue.severity` as an `IssueSeverity` enum in Python or a string in JSON.

| Value | Effect on new results |
| --- | --- |
| `info` | Records a decision such as selecting a fallback. |
| `warning` | Optional header inference failed but the grid and text are available. |
| `error` | Coverage is incomplete or uncertain. This includes unclassified images and unverified model output. |
| `critical` | Extraction failed for the affected page. Selected visual recovery can retain partial output. |

Info and warning issues alone allow a complete result even in strict mode.
One failed page among successful pages makes the document partial. All pages
failing makes it failed. A blank page can be complete. Completeness applies
to the extraction scope and does not certify transcription accuracy.

## HTTP client

Install separately with `pip install ./packages/client` from the checkout.
Start the server first; the client does not load local models.

```python
from trueparse_client import TrueParseClient

with TrueParseClient() as client:
    job_id = client.submit("report.pdf", mode="native")["id"]
    job = client.wait(job_id, timeout=300)
    if job["state"] in {"succeeded", "partial"}:
        document = client.result(job_id)
    else:
        raise RuntimeError(job)
```

- `submit` and `submit_batch` accept `mode`, `options`, and `idempotency_key`.
- Use `status` / `batch_status` to poll and `cancel` / `cancel_batch` to cancel.
- `result` returns a dictionary. To fetch a specific representation, use the [HTTP export endpoint](API_References.md#endpoints).
- A client wait timeout does not cancel the server job.
- `download(job_id, destination, format="json", view=None, table_id=None)` streams an export to an atomic destination.
- `APIError` exposes the HTTP status through its response and the server error code through `code`. Reads can retry transient failures. Upload retries require a new caller request.

## CLI equivalents

```sh
trueparse modes
trueparse prepare paddleocr --cache-dir ./model-cache
trueparse parse report.pdf --mode paddleocr --cache-dir ./model-cache --offline --format json --json-view structured --output ./exports
```

The parser CLI exits with **0** for complete results, **2** if it writes an
incomplete result and no input raises a handled error, and **1** if an input
raises a handled error. Inspect the status of any written result. The separate
`trueparse-client` command submits to an existing server and supports
`--wait-timeout` for long jobs.
