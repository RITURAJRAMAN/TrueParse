# Changelog

## [2.0.0] - 2027-01-02

### Added

- **Layout + built-in rectification (`PP-DocLayoutV4`)**: replaced `PP-DocLayoutV3` + separate `PP-LCNet_x1_0_doc_ori_onnx` with single-pass `PP-DocLayoutV4-int8-v2.onnx` (CPU, geometry head kept FP32) and `PP-DocLayoutV4_onnx` (GPU), adding quadrilateral corners (`quad_points`, optional inside `trueparse_ocr_v1`), pure-NumPy S2R + Kahn topological reading order, and built-in quarter-turn/skew rectification (`ocr_rectify=True`).
- **CPU OpenVINO runtime + configurable tiers**: added `openvino>=2025.0` to `ocr-cpu` with automatic fallback to `onnxruntime`, OpenVINO CPU inference for both `PP-DocLayoutV4-int8-v2.onnx` and `PP-OCRv6` (`enable_cpu_pinning=YES` under `LATENCY` hint for single-worker sequential execution; `THROUGHPUT` for concurrent multi-worker pools), and `PP-OCRv6` tiers (`tiny`, `small`, `medium`) via `ocr_tier` / `--ocr-tier`. `SLANet-plus` uses `onnxruntime` directly because OpenVINO `2026.5.1` lacks `Loop-14` conversion.
- **Layout hardening & deduplication**: added PaddlePaddle `PP-DocLayoutV4_onnx` `(N, 10)` quad + `query_indices` + S2R/warp decoding (`decode_paddle_v4_detection_outputs`), static batch-1 looping for fixed-batch INT8 exports, same-box IoU (`>= 0.85`) multi-label duplicate suppression (eliminates overlapping duplicate headers/titles and redundant OCR/VLM work), and preserved `quad_points` when unassigned OCR lines trigger block renumbering.
- **VLM robustness & batching**: added extreme aspect-ratio (`>= 200`) sliver crop guard before `PaddleOCRVLImageProcessor.smart_resize()` and pixel-area batch sorting in the Windows `transformers` fallback (restoring exact request order).
- **Resilient mirror downloads**: added pinned HuggingFace primary + ModelScope fallback URLs per `ocr-cpu` asset with identical SHA-256 verification.
- **GPU VLM upgrade**: upgraded optional GPU VLM from `PaddleOCR-VL-1.6` to `PaddleOCR-VL-1.8` (`Apache-2.0`, rev `7ce6ff8e4aac449e61f6086641912161b09216ae`) paired with `PP-DocLayoutV4` FP32 ONNX.
- **New `ParseConfig` / CLI options**: `ocr_tier` (`tiny`/`small`/`medium`, default `small`), `ocr_runtime` (`auto`/`openvino`/`onnxruntime`, default `auto`), `ocr_precision` (`fp32`/`bf16`, default `fp32`), `ocr_rectify` (default `True`), `--no-ocr-rectify`, and `trueparse prepare ocr --tier ...`. Manifest `backend_version` bumped to `"5"` with `ocr_tier`, `ocr_runtime`, and `ocr_precision`.

### Removed

- Removed redundant `orientation_onnx.py` and `pp-lcnet-doc-ori-onnx` preset after verifying 6/6 parity (`0°`/`90°`/`180°`/`270°`/`±5°`) on `PP-DocLayoutV4-int8-v2.onnx`.

### Performance

- Measured on 8-core AMD Ryzen 7 4800H (`scan3p.pdf`, 3 scanned pages, `small` tier, `ocr_dpi=150`):
  - `1.0.0` baseline (V3 + ori + ORT): `11.67s` cold / `7.37s` warm (`2.46 s/page`), `1.60 GB` RSS.
  - `2.0.0` (V4 INT8 OpenVINO + pinned `PP-OCRv6` OpenVINO `LATENCY` + duplicate box dedup, single worker on physical cores): `11.12s` cold / `4.14s` warm (`1.38 s/page`), `1.45 GB` RSS (**1.78× faster warm, 9% lower RSS vs `1.0.0`**).
  - Empirical notes: `rec_batch_num=6` without width padding beat larger batches (`16`–`32`) and 64 px padding on warm CPU latency and recall; `batch_size=16` was optimal on Windows GTX 1660 Ti (`50.0s` warm for 2p, `2.18 GB` peak VRAM, `23` → `22` blocks after dedup).
  - Concurrent multi-worker OpenVINO (`page_workers=3`) was slower (`6.94s`–`8.16s`) and used `5.69–6.54 GB` RSS due to duplicated caches, so `ocr_workers=0` defaults to 1 shared worker across physical cores (`ocr_workers > 0` still enables multi-worker pools).

## [1.0.0] - 2026-12-31

### Added

- Native PDF extraction with source geometry, reading order, font recovery, ruled and borderless table reconstruction, and conservative header inference (zero ML imports).
- Unified offline `ocr` mode: runs `NativeBackend` once, routes only scanned, CID-broken, or image-only pages (or all pages when `force_ocr=True`) to a single batched recognizer call, and preserves native pages alongside `trueparse_ocr_v1` OCR pages inside `document_collection` for mixed PDFs.
- **CPU (`ocr-cpu`)**: Pure ONNX Apache-2.0 pipeline (`PP-DocLayoutV3` ONNX + `PP-LCNet_x1_0_doc_ori` ONNX for `0°`/`90°`/`180°`/`270°` upright correction + full-page `PP-OCRv6` ONNX via `rapidocr` + `SLANet-plus` ONNX via `rapid-table` for table crops only) with zero PyTorch/PaddlePaddle imports and direct RGB/BGR `np.ndarray` handling (no PNG/base64 round-trips).
- **GPU (`ocr-gpu` / `ocr-gpu-win`)**: In-process `PaddleOCR-VL-1.6` via embedded `vllm.LLM` with cross-page batched region generation on Linux/WSL2/Docker, plus left-padded batched `transformers` fallback (hardware `bfloat16`/`float16` + `sdpa`) on native Windows CUDA and pure-Python OTSL table decoding.
- Canonical `trueparse_ocr_v1` provider schema (`SCHEMA_VERSION = "0.4.0"`) with zero-ML-import rendering across Markdown, JSON (`layout`/`structured`/`text`), HTML, JSONL, plain text, native table CSV, and optional XLSX.
- Unassigned non-figure OCR line recovery and uniform blank-page fast skip in `OnnxOCREngine`, plus `tables="off"` support and strict offline fail-fast checks for missing cached ONNX assets.
- `ParseConfig` OCR options: `ocr_engine` (`auto`/`onnx`/`vlm`), `ocr_dpi` (default `150`), `ocr_workers` (`0`), `force_ocr` (`false`), and `render_max_pixels` default `4_000_000`.
- Durable local HTTP API (`/v1/jobs`, `/v1/batches`, `/v1/capabilities`, `/health/live`, `/health/ready`, opt-in `/metrics`) with `Idempotency-Key`, cancellation, storage quotas/retention, and isolated workers with network audit hook.
- Independent `trueparse-client` package and CLI (`trueparse-client`), plus split `Dockerfile.cpu` and `Dockerfile.models` (`cpu` and `gpu` targets) with pre-created `rapid_table/models` for `--read-only` containers.

### Security

- Verify all cached model weights against release-pinned revisions and SHA-256 manifests with atomic `FileLock` preparation and strict `offline=True` enforcement.
- All runtime models and OCR dependencies are MIT / Apache-2.0 licensed (no `AGPL-3.0` weights or packages).
- Escape raw `<` / `<script>` markup in OCR Markdown exports, strip `<script>` blocks and `on*=` attributes in table HTML, and reject hard links, symlinks, and reparse points in managed job storage (while safely handling delete-pending Windows SQLite `-shm` entries).

### Breaking changes from 0.1.x

- Public modes are `native` (default) and `ocr`. Legacy `glmocr`, `paddleocr`, `docling`, `zeroocr`, and `auto` modes and `doclayout-yolo` are removed.
- Use `Parser().parse(...)` and explicit `ExportSpec` requests. Layout, structured, and text are JSON views; standalone text uses `format="text"`.
- Removed obsolete `vision_mode`, `vision_max_tokens`, and `vision_region_timeout` options from new requests (saved jobs with old defaults remain readable).
- Local HTTP API uses durable jobs and batches with no API key required; the client is installed separately (`trueparse-client`).

### Known limitations

- Complex layouts, tiny text, and dense tables can still produce OCR errors; inspect `status`, `issues`, and layout JSON evidence.
- CPU ONNX latency measures ~`2.57–2.93 s/page` warm on typical pages (`~4.8 s/page` on dense multi-table pages); Linux GPU (`vllm` + `onnxruntime-gpu`) throughput remains to be benchmarked on a Linux CUDA host.

## [0.1.3] - 2026-11-18

### Added
- Restored durable jobs and batches with SQLite leases, cancellation,
  idempotent submissions, bounded workers, progress and expiring stored results.
- Added typed SDK job/batch methods and lazy local `parse_many`/`aparse_many`
  iterators.
- Added automatic managed job processing in `trueparse serve` and Docker Compose.
- Added versioned 1.0 contracts for job, batch and outcome records.
- Added a public 3.0 canonical document contract with typed nodes, reading order,
  page fragments, assets, issues and representation accounting.
- Added bounded OCR threading and explicit OCR initialization, recognition and
  render failure diagnostics.

### Changed
- Kept public root imports and the 3.0 document schema stable.
- Made Markdown, text, HTML, JSON and chunks independently requested in-memory
  representations.
- Moved the ASGI entry point to `trueparse.api.app:app`.
- Unified Docker startup around one API container with managed job storage.
- Made authentication optional for every bind address.
- Made invalid upload-size and job configuration fail clearly at startup.
- Made wheel data inclusion explicit for bundled schemas and the `py.typed` marker.
- Added heartbeat and scheduler error reporting, fenced recovery and shutdown
  cleanup for interrupted jobs.

## [0.1.2] - 2026-08-25

### Security
- **Arbitrary Write Path**: The `output_path` request field let any caller write parsing output to any directory the process could reach. The output root is now server-controlled via `TRUEPARSE_OUTPUT_ROOT`.
- **Arbitrary File Read**: `POST /v1/documents/inspect` accepted a server-side `file_path`. It now takes a file upload.
- **Path Traversal**: Removed the `output_root` query parameter from the retrieval endpoints; `document_id` and `asset_id` are sanitized and re-checked for containment.
- **Unbounded Upload Memory**: Uploads are streamed to disk with the size limit enforced mid-stream (`TRUEPARSE_MAX_UPLOAD_MB`, default 200).
- **Optional API-Key Auth**: Set `TRUEPARSE_API_KEY` to require an `X-API-Key` header. Unset by default.
- **Optional CORS**: `TRUEPARSE_CORS_ORIGINS` enables CORS for an explicit origin list. Disabled by default.

### Added
- **Local OCR** (`pip install trueparse[ocr]`): Scanned pages recognized via RapidOCR/ONNX. OCR text carries `ocr_model` provenance and per-page confidence. No-ops when the extra is absent.
- **RAG Chunking** (`--chunks`): Writes `chunks.jsonl` with heading breadcrumb, page range, bounding boxes, and element IDs per chunk. Tables are never split.
- **`trueparse chunk`**: Re-chunks an existing `document.json` without re-parsing.
- **HTML and Text Export** (`--html`, `--text`).
- **Encrypted PDF Support**: `password` option on the SDK, CLI, and API.
- **Unruled Table Detection**: The `accurate` profiles also run PyMuPDF's `text` strategy.
- **Cross-Page Table Merging**: Continuation tables are folded into their predecessor.
- **Formula Detection**: Maths-heavy blocks are tagged as `EQUATION` elements.
- **`py.typed` marker**, **`trueparse --version`**, and capability flags on `/health`.

### Fixed
- **Windows Atomic-Write Crash**: `storage/filesystem.py` called `time.sleep()` without importing `time`, so the `PermissionError` retry path raised `NameError`.
- **Fabricated Table Spans**: `row_span`/`col_span` were hardcoded to `1`. Spans are now measured from the cell grid, and the HTML export emits real `colspan`/`rowspan`.
- **Dropped Table Cells**: Span detection absorbed narrow spacer columns, discarding real cells in financial tables.
- **Vector Figures Not Deduplicated**: Vector crops were stored with an empty `sha256`, so a repeated logo was written once per page.
- **Broken Section Nesting**: A heading at the same level as the previous one became its child rather than its sibling.
- **Numbered Headings Read as Lists**: `1. Introduction` matched the bullet pattern before the heading pattern.

### Changed
- **Parsing Profiles Now Apply**: `profile` was accepted everywhere and read nowhere. Each profile now sets render DPI, table strategies, span detection, merging, and OCR aggressiveness.
- **Document-Wide Heading Detection**: Body font size is a character-weighted mode across the whole document, combined with numbering patterns.
- **N-Column Reading Order**: Column boundaries are discovered from whitespace gutters instead of a hardcoded page midline.
- **Paragraph Merging**: Sentences split across columns and pages are rejoined, and hyphenated line breaks repaired.
- **Quality Scores Are Measured**: `layout_confidence` and `table_score` were constants. Scores now derive from coverage, overlap, unclassified ratio, OCR confidence, and table completeness.
- **Process-Based Workers**: The queue defaults to a `ProcessPoolExecutor`; set `TRUEPARSE_WORKER_MODE=thread` to opt out.
- **Stale Job Recovery**: Jobs left mid-flight by a killed process are failed at startup. SQLite runs in WAL mode.
- **Single-Sourced Version**: Read from distribution metadata instead of four hardcoded copies.
- **Schema version raised to `1.1`.**
- **Docker**: Dropped unused Tesseract packages; OCR included by default (`--build-arg INSTALL_OCR=false` to opt out).

### Removed
- `output_path` form field and `output_root` query parameter (see Security).
- `InspectDocumentRequest` schema and the JSON body form of `/v1/documents/inspect`.

### Migration Notes
- Drop `output_path` / `output_root` from API calls and set `TRUEPARSE_OUTPUT_ROOT` on the server. They are ignored, not rejected.
- `/v1/documents/inspect` now takes `multipart/form-data` with a `file` field.
- `ParseOptions.render_dpi` defaults to `None` (use the profile's DPI) instead of `150`.
- `TableElement.cells` may contain fewer than `rows * columns` entries, since cells covered by a span are omitted.
- The SDK, CLI, and `document.json` shape are otherwise backwards compatible.

---

## [0.1.1] - 2026-08-25

### Fixed
- **Duplicate Logging**: Set `logger.propagate = False` and unified logger namespace under `"trueparse"` to prevent double-printed console output.
- **Cross-Platform CLI Compatibility**: Replaced non-ASCII table glyphs with universal text formatting for legacy Windows console compatibility.

### Added
- **CLI Serve Command**: Added `trueparse serve` command to start the FastAPI server and Swagger docs directly from the terminal.
- **Top-Level Package Exports**: Exposed `PDFInspector` and `DocumentInspection` at the root `trueparse` namespace for rapid forensics inspection.

---

## [0.1.0] - 2026-08-25

### Added
- **Native Document Parsing Engine**: High-speed, local-first PDF parser powered by MuPDF C-engine bindings (`pymupdf` and `pymupdf-layout`).
- **True Visual Asset Extraction**: Direct raster image stream extraction with sub-pixel bounding coordinates.
- **Cryptographic Asset Deduplication**: SHA-256 visual hashing to deduplicate logos, icons, and repeated assets across pages.
- **Structural Table Reconstruction**: Ruled and unruled table extraction with cell coordinates, row/column spans, Markdown, and HTML serialization.
- **Multi-Column Reading Order**: Bounding-box spatial geometry engine to reconstruct natural reading flow across complex multi-column layouts.
- **Section & Heading Hierarchy**: Document graph builder reconstructing heading trees (`title`, `h1`, `h2`, `h3`) and parent-child containment.
- **Asynchronous Task Queue**: Local-first background execution engine backed by SQLite (`data/jobs.db`) with real-time page-by-page progress tracking.
- **Multi-File Parallel Batch Processing**: Support for concurrent multi-document batch parsing across available CPU cores.
- **Unified Interfaces**:
  - Python SDK (`from trueparse import TrueParser, PDFParser, ParseOptions`).
  - Command-Line Interface (`trueparse parse`, `trueparse parse-async`, `trueparse batch`, `trueparse inspect`).
  - FastAPI REST microservice with interactive OpenAPI/Swagger (`/docs`) and ReDoc (`/redoc`) documentation.
  - Production Dockerfile and Docker Compose environment.
- **Quality & Provenance Scoring**: Confidence evaluation and element-level provenance tracking (`native_pdf`, `ocr`, `heuristic`).
