# Changelog

## [2.0.0b1] - Unreleased

### Extraction results

- All modes emit schema 0.4.0 with issue severity. Header inference warnings
  alone no longer make preserved grids partial. Unverified coverage remains partial.
- Python results expose coverage, issue counts, elapsed time and provenance.
- Remove obsolete `vision_mode`, `vision_max_tokens` and `vision_region_timeout`
  from new requests. Saved jobs with the old defaults remain supported.

### Security

- Verify cached model weights against release-pinned hashes, and verify the
  GLM and Paddle component revision records before using their bundles.
- Restrict ZeroOCR checkpoint loading to the exact classes required by the
  supported checkpoint. Reprepare incompatible caches rather than bypassing validation.

### Added

- Native PDF extraction with source geometry, reading order, and table reconstruction.
- Optional local Docling, GLM-OCR, PaddleOCR-VL, and ZeroOCR presets. Native remains the default; model inference can use a prepared cache offline.
- Durable local API jobs and batches with cancellation, idempotent submissions, and user-controlled storage.
- A separate `trueparse-client` package and native or model-specific Docker builds.
- Native-first automatic OCR with a prepared Docling bundle, bounded native
  batch workers and native page streaming.
- Opt-in job artifact quotas, retention and metrics.
- Plain text, HTML, JSONL, native table CSV and optional XLSX exports.
- Preserve usable native text during automatic OCR selection, and preserve
  signed numeric literals in CSV.
- Remove unpublished files before retrying interrupted jobs. Keep incomplete
  expiration pending and release the database write lock before reading results.
- Use a pinned ONNX RapidOCR bundle for Docling, preserve existing PDF text,
  and report missing numeric tokens compared with the native text layer.
- Separate aligned numeric columns in borderless tables and keep ambiguous
  candidates as source text.
- Retry one interrupted worker attempt when cleanup succeeds, retaining a
  sanitized error type and process exit code for diagnosis.
- Add portable native table IDs, a writable detector configuration directory,
  and a `--no-xet` model preparation option.

### Breaking changes from 0.1.x

- Use `Parser().parse(...)` and explicit export requests. Layout, structured
  and text are JSON views. Standalone text uses `format="text"`. Page-oriented
  JSONL is available for downstream chunking.
- The local HTTP workflow uses jobs and batches rather than the old immediate parse endpoint. The client is installed separately, and the local server does not require an API key.
- Model choice is explicit; installing a model extra does not change the default mode.

### Beta limitations

- Complex layout and OCR accuracy vary by document. Partial results report known issues, and layout JSON retains source evidence for review.
- Model processing time depends on hardware and page complexity; dense pages can take several minutes.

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
