# TrueParse

Offline PDF extraction for Python applications and local HTTP services.

- **Outputs:** Markdown, JSON, plain text, HTML, JSONL, native table CSV and optional XLSX.
- **Default:** Native parsing; optional local OCR and layout models.
- **Release:** `2.0.0`. See the [changelog](CHANGELOG.md) for migration notes.

**Jump to:** [Install](#install) · [Python](#python) · [Outputs](#outputs) · [CLI](#cli) · [HTTP API](#http-api) · [Python client](#python-client) · [Docker](#docker) · [Storage](#storage)

## Install

Run these commands from the repository checkout. The base package requires Python 3.10+.

| Mode | Install | Parse to Markdown | What it does |
| --- | --- | --- | --- |
| Native (default) | `pip install .` | `trueparse parse report.pdf --format markdown` | Extracts embedded PDF text and supported tables without OCR (zero ML imports) |
| OCR (CPU) | `pip install ".[ocr-cpu]"` | `trueparse parse report.pdf --mode ocr --format markdown` | Native-first router with `PP-DocLayoutV4` INT8 ONNX + `PP-OCRv6` (`tiny`/`small`/`medium`) on OpenVINO (with ONNX Runtime fallback) + `SLANet-plus` (table crops only) |
| OCR (GPU, Linux/Docker) | `pip install ".[ocr-gpu]"` | `trueparse parse report.pdf --mode ocr --device cuda --format markdown` | Native-first router with `PP-DocLayoutV4` FP32 ONNX + in-process `vllm.LLM` (`PaddleOCR-VL-1.8`) |
| OCR (GPU, Windows) | `pip install ".[ocr-gpu-win]"` | `trueparse parse report.pdf --mode ocr --device cuda --format markdown` | Native-first router with `PP-DocLayoutV4` FP32 ONNX + batched `transformers` (`PaddleOCR-VL-1.8`) |

- Add `server` for HTTP: `pip install ".[server]"` or `pip install ".[server,ocr-cpu]"`.
- Installed extras do not change the default mode (`native`).

- First model use downloads and verifies its pinned Apache-2.0 weights via SHA-256 manifest. To prefetch, run `trueparse prepare ocr` (or `trueparse prepare ocr --device cuda` for GPU). Native needs no weights.
- The same mode names (`native`, `ocr`) work in Python (`mode=...`) and HTTP submissions (multipart `mode`). For HTTP, install the extra with `server` and enable OCR with `trueparse serve --enable-modes native ocr`.

## Python

See the [SDK reference](docs/SDK_References.md) for parser options and the HTTP client.

```python
from trueparse import ExportSpec, ParseConfig, Parser

with Parser() as parser:
    result = parser.parse("document.pdf", page_numbers=[1])
    print(result.document.status)
    print(result.render(ExportSpec(format="markdown")))
    result.export(ExportSpec(view="structured"), "document.json")
```

### Choose how to parse

| Need | Use |
| --- | --- |
| Parse all pages | `parser.parse(path_or_bytes)` |
| Select PDF pages | `parser.parse(path, page_numbers=[1, 3])` (one-based) |
| Enable OCR for one call | `parser.parse(path, mode="ocr")` after installing `ocr-cpu`, `ocr-gpu`, or `ocr-gpu-win` |
| Process multiple PDFs | Iterate over `parser.parse_many(paths)`; input and I/O errors are yielded per file |
| Reject partial results | `Parser(ParseConfig(errors="strict"))`; catch `PartialResultError` from `trueparse.exceptions` and inspect its `result` |

- Omit `mode` for native parsing. There is no constructor or persistent mode.
- Inspect document status and page issues before trusting partial results.
- Use `ocr_engine="onnx"` (CPU), `ocr_engine="vlm"` (GPU), or `ocr_engine="auto"`.
- On CPU, tune speed/accuracy with `ocr_tier` (`"tiny"`, `"small"`, `"medium"`), `ocr_runtime` (`"auto"`, `"openvino"`, `"onnxruntime"`), `ocr_precision` (`"fp32"`, `"bf16"` for OpenVINO `PP-DocLayoutV4`), and `ocr_rectify` (`True` by default).

### Models and caching

- First use downloads and verifies the selected Apache-2.0 weights via SHA-256 manifest.
- Prefetch before going offline: `trueparse prepare ocr` (or `trueparse prepare ocr --device cuda`), then use `Parser(offline=True)`.
- Set `device`, `cache_dir`, or `TRUEPARSE_MODEL_CACHE` to control placement.
- Reuse a parser across calls. Switching model presets evicts the previous runtime; native calls do not load or evict models. Close the parser or use a context manager.

## Outputs

| Output | Request | Contents |
| --- | --- | --- |
| Markdown | `ExportSpec(format="markdown")` | Logical reading order and tables; not a pixel-perfect PDF replica |
| Text, HTML, JSONL | `ExportSpec(format="text")` (or `"html"`, `"jsonl"`) | Readable or page-oriented exports |
| CSV | `ExportSpec(format="csv", table_id=...)` | A single native table |
| XLSX | `ExportSpec(format="xlsx")` | Native tables as worksheets. Install `trueparse[xlsx]` and use `result.export()` |
| Layout JSON | `ExportSpec(view="layout")` | Full extraction evidence |
| Structured JSON | `ExportSpec(view="structured")` | Ordered elements with geometry or the upstream provider document |
| Text JSON | `ExportSpec(view="text")` | Text in JSON; not a standalone text file |

- All modes emit schema 0.4 records. OCR pages retain `trueparse_ocr_v1` (or `document_collection` for mixed native + OCR PDFs).
- Native handles embedded text and supported table grids. Use `mode="ocr"` for scans and CID-broken pages.
- Complex layouts, borderless tables, unsupported font encodings, and OCR can still produce errors.
## CLI

```sh
trueparse parse report.pdf --format json --json-view structured
trueparse parse scan.pdf --mode ocr --format markdown
```

## HTTP API

See the [API reference](docs/API_References.md) for request fields, job states, and errors.

```sh
pip install ".[server]"
trueparse serve
```

- Default address: `127.0.0.1:8000`. No credentials are required; this is a local service, not a hosted multi-user service.
- To enable OCR, install `.[server,ocr-cpu]` (or `.[server,ocr-gpu]` / `.[server,ocr-gpu-win]`) and run `trueparse serve --enable-modes native ocr --job-timeout 1800`. Enabled weights are prepared before readiness. Requests still default to native.

| Action | Route |
| --- | --- |
| Submit one PDF | `POST /v1/jobs`; multipart `file` |
| Submit several PDFs | `POST /v1/batches`; repeated multipart `files` |
| Poll | `GET /v1/jobs/{id}` or `GET /v1/batches/{id}` |
| Fetch result or export | `GET /v1/jobs/{id}/result` or `/export?format=json&view=structured` |
| Cancel | `POST /v1/jobs/{id}/cancel` or `POST /v1/batches/{id}/cancel` |
| Discover capabilities | `GET /v1/capabilities`, `/openapi.json`, `/health/live`, `/health/ready` |

Submission also accepts multipart `mode` and `options` (a JSON-encoded parse configuration).
Submit a job, then substitute the returned `id` below:

```sh
curl -F "file=@report.pdf" http://127.0.0.1:8000/v1/jobs
curl http://127.0.0.1:8000/v1/jobs/JOB_ID
curl "http://127.0.0.1:8000/v1/jobs/JOB_ID/export?format=markdown"
```

Submission returns HTTP 202. Poll until `succeeded` or `partial` before
requesting an export; handle `failed` and `cancelled` as terminal outcomes.
For Markdown, omit `view`. The default server address is `127.0.0.1:8000`.

### Default service limits

| Limit | Default |
| --- | --- |
| File size | 32 MiB |
| Batch size | 20 documents / 64 MiB |
| Concurrent uploads | 4 |
| Outstanding jobs | 100 |
| Job timeout | 120 seconds |
| Worker RSS limit | 4,096 MiB |

- Override queue, timeout, and RSS limits with `--max-pending-jobs`, `--job-timeout`, and `--worker-memory-mb`.
- One coordinator owns each data directory. Jobs survive restart with bounded document-level retries.
## Python client

Install the independent client with `pip install -e ./packages/client`.
Its `submit(..., mode="ocr")` and `submit_batch(..., mode="ocr")`
methods use server-side resources. Omitted mode is native.

```python
from trueparse_client import TrueParseClient

with TrueParseClient() as client:
    job_id = client.submit("report.pdf")["id"]
    job = client.wait(job_id, timeout=300)
    if job["state"] in {"succeeded", "partial"}:
        document = client.result(job_id)  # Full result as a dictionary
    else:
        raise RuntimeError(job)
```

A client wait timeout does not cancel the server job. Keep the ID and resume
polling or cancel explicitly.

## Docker

### Pull from GitHub Container Registry

After publication, pull the image for your mode from
`ghcr.io/riturajraman/trueparse`.

| Mode | Tag |
| --- | --- |
| Native | `2.0.0`, `2.0.0-native`, or `latest` |
| OCR (CPU, OpenVINO + INT8 ONNX) | `2.0.0-ocr-cpu` or `ocr-cpu` |
| OCR (GPU, vLLM + CUDA ONNX) | `2.0.0-ocr-gpu` or `ocr-gpu` |

```sh
docker pull ghcr.io/riturajraman/trueparse:2.0.0-ocr-cpu
docker run --rm -p 127.0.0.1:8000:8000 -v trueparse-jobs:/var/lib/trueparse ghcr.io/riturajraman/trueparse:2.0.0-ocr-cpu
```

Substitute the tag you want. Model weights are bundled in the OCR images; send
`mode=ocr` to use them. Requests without a mode stay native. For read-only GPU
containers (`--read-only`), mount an executable tmpfs (`--tmpfs /tmp:size=2g,exec`)
so Triton can load its compiled kernels.

### Build locally from the checkout

The [native Dockerfile](packaging/docker/Dockerfile.cpu) contains no model assets.
The [model Dockerfile](packaging/docker/Dockerfile.models) provides `cpu`
(pure ONNX, zero PyTorch) and `gpu` (`vllm` + `onnxruntime-gpu`) targets and
embeds verified Apache-2.0 weights during build. It starts offline with `ocr`
enabled; requests still default to native.
The model images use a 3,600-second job timeout. Override the server command
when your document sizes require a different execution budget.

```sh
docker build -f packaging/docker/Dockerfile.cpu -t trueparse:native .
docker run --rm -p 127.0.0.1:8000:8000 -v trueparse-jobs:/var/lib/trueparse trueparse:native
```

For an OCR image, build with
`docker build -f packaging/docker/Dockerfile.models --target cpu -t trueparse:ocr-cpu .`
(or `--target gpu -t trueparse:ocr-gpu .`) and substitute that tag in the run
command. Send `mode=ocr` when submitting jobs that need it. Keep the localhost
port binding unless you deliberately want other hosts to reach this
credential-free API.

## Development and release status

```sh
pip install -e ".[server,dev]" -e ./packages/client
pytest
ruff check src tests packages/client tools
ruff format --check src tests packages/client tools
```

TrueParse's own code is [MIT licensed](LICENSE). See the [changelog](CHANGELOG.md)
for version history.

## Queue admission and retry keys

The server defaults to 100 outstanding documents, counting queued, running and
cancel-requested jobs. Set `--max-pending-jobs N` or
`create_app(max_pending_jobs=N)`. Batch children count individually; a batch
is accepted entirely or rejected with HTTP 429 and Retry-After. Completed jobs
do not count against this limit. This is not a disk quota.

An optional `Idempotency-Key` header makes job and batch submissions retry-safe.
Keys contain 1–128 visible ASCII characters and are scoped to the data directory.
Matching retries return the existing job/batch with its current state, even when
the queue is full. Changing document bytes, filenames, document order, mode,
effective parsing options, or single-job/batch operation returns HTTP 409.
Keys persist across server restarts and have no automatic expiry. No key means
each submission is independent. The client does not automatically retry uploads.

```python
job = client.submit("report.pdf", mode="native", idempotency_key="report-run-001")
```

Use `trueparse-client report.pdf --idempotency-key report-run-001` from the CLI.
The server reports storage-write failures as HTTP 507 for insufficient disk space
or HTTP 503 for other storage/database availability problems.

## Storage

Use `--max-storage-bytes` to bound managed upload and result bytes,
`--max-result-bytes` to cap each saved result, and `--retention-seconds` to
expire artifacts of terminal jobs. All three are opt-in. SQLite metadata,
request spooling and model caches are outside the artifact quota.
The coordinator checks retention once a minute. Job records and batch history
remain available after expiration.
Use `--data-dir` for job metadata/uploads/results and `--cache-dir` (or
`TRUEPARSE_MODEL_CACHE`) for model assets. Python accepts `Parser(cache_dir=...)`
and `create_app(data_dir=..., cache_dir=...)`.

Bind-mount or use a Docker volume at `/var/lib/trueparse` for job data.
Mount model assets at `/opt/trueparse/models`, or choose another path with
`TRUEPARSE_MODEL_CACHE`. Mounting over preloaded model assets hides them; use
an already prepared cache for offline model images. Read-only prepared caches
are supported. Job storage must be writable by container UID 10001.

Stop the server before moving its data directory; preserve the SQLite database
and job subdirectories together. Use
`trueparse jobs --data-dir JOB_DIR cleanup --older-than-seconds 86400 --dry-run`
to preview terminal-job expiration. Omit `--dry-run` to remove the eligible
artifacts. Retry keys remain reserved unless cleanup runs with
`--reuse-expired-keys`. Batch keys are reusable only after every child expires.

## Sustained-job checks

`python tools/soak_jobs.py report.pdf --jobs 40 --data-dir output/soak`
runs bounded batches, retries each submission with the same key, validates
source/mode consistency, and records worker RSS. All results remain in the
chosen directory. Add `--mode ocr --cache-dir .models` to exercise model reuse.
A finite run is diagnostic evidence, not proof that all long-running workloads
are leak-free.
