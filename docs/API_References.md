# TrueParse v2 HTTP API

## Start the server

```sh
pip install ".[server]"
trueparse serve
```

The default base URL is `http://127.0.0.1:8000`. The local service does not
require credentials. To enable a model, install its extra alongside `server`,
then start with `trueparse serve --enable-modes paddleocr` (or the desired mode).
Omitting the request mode always selects native.

The service is intended for loopback and trusted private networks. Deploy it
under a dedicated unprivileged account or the non-root container user. Give
that account exclusive write access to the job directory and use a read-only
prepared model directory when possible. Apply OS-level network and filesystem
isolation if the service accepts untrusted documents. The worker blocks Python
IP socket operations and DNS, and sets offline model flags. Native extension
networking requires OS-level controls.

`--worker-cpu-seconds` optionally limits observed CPU time per job across the
worker process tree. Wall time and memory limits still apply. CPU accounting
samples live processes and can miss short-lived subprocesses. Worker scratch
files use a private directory under the job data root. The coordinator normally
cleans it on exit, cancellation and timeout. After a host crash, an operator
can remove abandoned `.worker-*` directories while the service is stopped.
To enable automatic routing, use `trueparse serve --enable-modes auto`. Install
the Docling extra and prepare its bundle for local OCR. With no local bundle,
automatic mode keeps the native result and reports unresolved OCR candidates.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health/live` | Check process liveness |
| GET | `/health/ready` | Check job coordinator readiness |
| GET | `/metrics` | Opt-in Prometheus job counts by state |
| GET | `/v1/capabilities` | Discover enabled modes, limits, and formats |
| GET | `/openapi.json` | Read the machine-readable HTTP contract |
| POST | `/v1/jobs` | Submit one PDF |
| GET | `/v1/jobs/{id}` | Read job status |
| GET | `/v1/jobs/{id}/result` | Read the full saved document |
| GET | `/v1/jobs/{id}/export` | Fetch Markdown or a JSON view |
| POST | `/v1/jobs/{id}/cancel` | Request cancellation |
| POST | `/v1/batches` | Submit multiple PDFs |
| GET | `/v1/batches/{id}` | Read batch status and child jobs |
| POST | `/v1/batches/{id}/cancel` | Cancel outstanding child jobs |

## Submit and retrieve

Enable metrics with `trueparse serve --metrics`. Counts include retained job
records. Readiness checks the coordinator and job database. The CLI service
logs job start and completion with the mode, attempt, state and elapsed time
from submission. These records omit filenames and document contents.

All modes report document schema `0.4.0` in `/v1/capabilities`. JSON issue
records carry [severity](SDK_References.md#issue-severity). Check both
document and page issues, including on successful jobs with warnings.

| Input | Value |
| --- | --- |
| `file` | Required PDF file for a single job |
| `files` | Repeat this multipart field for batch uploads |
| `mode` | `native` (default), `auto`, `glmocr`, `paddleocr`, `zeroocr`, or `docling`; must be enabled |
| `options` | Optional JSON-encoded [parse configuration](SDK_References.md#parse-configuration) |
| `Idempotency-Key` header | Optional 1–128 visible ASCII characters; retry the same upload with the same key |

```sh
curl -F "file=@report.pdf" -F "mode=native" http://127.0.0.1:8000/v1/jobs
curl http://127.0.0.1:8000/v1/jobs/JOB_ID
curl "http://127.0.0.1:8000/v1/jobs/JOB_ID/export?format=json&view=structured"
```

- Submission returns **202** with an ID. Poll while queued or running; a cancellation can pass through `cancel_requested`.
- `succeeded`, `partial`, `failed`, and `cancelled` are terminal. Fetch and inspect results for `succeeded` and `partial`; partial does not mean complete extraction.
- For JSON, choose `layout` (default), `structured`, or `text`. Omit `view` for Markdown, plain text, HTML, CSV or JSONL. Use `format=text` for plain text. For CSV, choose a native table with `table_id` when more than one exists.
- Managed expiration retains job status and returns HTTP 410 when retrieving expired artifacts. Storage quota failures during submission return HTTP 507.
- With the `xlsx` extra installed, `format=xlsx` downloads native tables as a workbook. Omit `table_id` to include all native tables.
- Use child job IDs to retrieve batch results. A batch can have mixed outcomes.

### Response fields

| Response | Fields to use |
| --- | --- |
| Job | `id`, `batch_id`, `name`, `state`, `mode`, `created`, `attempt`, `error` |
| Batch | `id`, aggregate `state`, `counts` by child state, and `jobs` |
| Result | The [document envelope](SDK_References.md#document-envelope), not the job status object |
| Export | Raw Markdown or a JSON document/view, not wrapped in a job object |

Retrying a submission with the same idempotency key and the same inputs returns the
existing job or batch. Changing the files, order, options, or mode with that key
returns 409. A client timeout does not cancel a job.

## Limits and errors

| HTTP status | Meaning |
| --- | --- |
| 404 | Unknown job or batch |
| 409 | Result not available or idempotency key conflicts with a different submission |
| 413 | Upload exceeds applicable size limit |
| 422 | Invalid PDF, mode, options, or export request |
| 429 | Queue or concurrent-upload capacity reached; check `Retry-After` |
| 503 / 507 | Coordinator or storage unavailable / insufficient storage |

| Default | Limit or setting |
| --- | --- |
| 32 MiB per PDF; 500 pages | Input limits; HTTP options can lower but not raise them |
| 20 PDFs / 64 MiB per batch | A batch counts each child against queue capacity |
| 4 concurrent uploads; 65 MiB request body | Upload admission limits |
| 100 outstanding jobs | `--max-pending-jobs` |
| 120 seconds per job | `--job-timeout`; model images default to 3,600 seconds |
| 4,096 MiB worker RSS | `--worker-memory-mb` |
| `.trueparse` | Local job storage; override with `--data-dir` |

Accepted files and results are not automatically expired. The server job timeout
and the HTTP client's response timeout are separate. For container install and
volume examples, see the [Docker section](../README.md#docker).
