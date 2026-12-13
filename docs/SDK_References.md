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
| `result.document` | Typed document, page records, issues, and extraction evidence |
| `result.render(spec=None)` | Returns a string; defaults to layout JSON |
| `result.export(spec, destination)` | Writes the requested output and returns its path |

Models are selected on each call. For example, use `parser.parse("scan.pdf",
mode="paddleocr")` after installing the Paddle extra. Native uses no weights.
Model presets download their weights on first use; use `trueparse prepare MODE`
and then `Parser(offline=True)` for a prepared offline cache.

## Parse configuration

Pass `ParseConfig(...)` to `Parser`, or send its fields as HTTP `options`.
Unknown fields are rejected; the HTTP server can impose stricter limits.

| Field | Default | Meaning |
| --- | --- | --- |
| `max_file_bytes` | 32 MiB | Maximum input size in bytes |
| `max_pages` | 500 | Maximum source PDF pages |
| `errors` | `continue` | Use `strict` to raise on incomplete results |
| `tables` | `ruled` | Native table strategy; `off` disables tables where supported and is rejected by GLM and Paddle |
| `table_headers` | `conservative` | Native header inference; use `off` to disable it |
| `render_max_pixels` | 8,000,000 | Pixel budget for model paths that render pages directly |
| `image_assets` | `metadata` | `off`, `metadata`, or `embedded` |

Review page issues on partial results. In strict local mode, catch
`trueparse.exceptions.PartialResultError` and inspect its `result`.

## Output selection

| Request | Output |
| --- | --- |
| `ExportSpec()` or `ExportSpec(view="layout")` | Full layout JSON and extraction evidence |
| `ExportSpec(view="structured")` | Ordered structure or preserved provider document |
| `ExportSpec(view="text")` | Text in JSON |
| `ExportSpec(format="markdown")` | Markdown; omit the JSON view |

No file is created by `parse` or `render`. To regenerate Markdown from saved layout
JSON, validate it with `trueparse.ir.Document.model_validate_json(...)`, then wrap
the document in `ParseResult` and render. Provider outputs require their respective
serialization dependencies.

### Document envelope

| Field | How to use it |
| --- | --- |
| `status`, `issues`, `pages[].issues` | Distinguish complete, partial, or failed extraction and inspect diagnostics |
| `source_sha256`, `page_count`, `selected_page_numbers` | Identify the original input and confirm the one-based page selection |
| `schema_version` | Native and ZeroOCR emit 0.2.0; the full model pipelines emit 0.3.0 |
| `provider_schema`, `provider_document` | Identify and preserve the upstream document structure when present |
| `manifest` | Inspect the mode, backend, and available provenance |

Page records use zero-based `index` even though the parser accepts one-based
page selections. Use the reported coordinate space rather than assuming all
providers emit the same geometry. The text JSON view omits structure and is not
intended for reconstructing Markdown.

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
