"""Command line interface sharing the document-scoped mode contract."""

import argparse
import json
import logging
import math
import os
import sys
from pathlib import Path

from .api import Parser
from .config import EXPORT_MEDIA_TYPES, ExportSpec, ParseConfig
from .exceptions import TrueParseError
from .limits import (
    DEFAULT_JOB_TIMEOUT,
    DEFAULT_PENDING_JOBS,
    DEFAULT_WORKER_MEMORY_MB,
)
from .models import ModelManager
from .presets import PARSE_MODES, PRESETS


def main():
    parser = argparse.ArgumentParser(prog="trueparse")
    commands = parser.add_subparsers(dest="command", required=True)
    parse = commands.add_parser("parse", help="Parse PDFs; omitted mode always means native")
    parse.add_argument("files", nargs="+")
    parse.add_argument("--mode", choices=PARSE_MODES, default="native")
    parse.add_argument("--format", choices=list(EXPORT_MEDIA_TYPES), default="json")
    parse.add_argument("--table-id")
    parse.add_argument("--ocr-engine", choices=["auto", "onnx", "vlm"], default="auto")
    parse.add_argument("--ocr-tier", choices=["tiny", "small", "medium"], default="small")
    parse.add_argument("--ocr-runtime", choices=["auto", "openvino", "onnxruntime"], default="auto")
    parse.add_argument("--ocr-precision", choices=["fp32", "bf16"], default="fp32")
    parse.add_argument("--no-ocr-rectify", action="store_true")
    parse.add_argument("--ocr-dpi", type=int, default=150)
    parse.add_argument("--json-view", choices=["layout", "structured", "text"])
    parse.add_argument("--tables", choices=["off", "ruled", "auto"], default="ruled")
    parse.add_argument("--table-headers", choices=["off", "conservative"], default="conservative")
    parse.add_argument(
        "--image-assets", choices=["off", "metadata", "embedded"], default="metadata"
    )
    parse.add_argument("--output", type=Path, default=Path("output"))
    prepare = commands.add_parser("prepare", help="Optional model prefetch for offline deployment")
    prepare.add_argument("modes", nargs="+", choices=list(PRESETS))
    prepare.add_argument("--tier", choices=["tiny", "small", "medium"], default="small")
    prepare.add_argument(
        "--no-xet", action="store_true", help="Use HTTPS instead of the Xet transfer backend"
    )
    commands.add_parser("modes", help="List parsing presets")
    inspect = commands.add_parser("inspect", help="Report a PDF's extraction coverage as JSON")
    inspect.add_argument("file", type=Path)
    jobs = commands.add_parser("jobs", help="Manage local job artifacts")
    jobs.add_argument("--data-dir", type=Path, default=Path(".trueparse"))
    job_commands = jobs.add_subparsers(dest="job_command", required=True)
    cleanup = job_commands.add_parser("cleanup", help="Expire artifacts of terminal jobs")
    cleanup.add_argument("--older-than-seconds", type=int, required=True)
    cleanup.add_argument("--dry-run", action="store_true")
    cleanup.add_argument("--reuse-expired-keys", action="store_true")
    serve = commands.add_parser("serve", help="Run the supervised background-job API")
    serve.add_argument("--data-dir", type=Path, default=Path(".trueparse"))
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument(
        "--enable-modes",
        nargs="+",
        choices=PARSE_MODES,
        default=os.environ.get("TRUEPARSE_ENABLED_MODES", "native").split(","),
    )
    serve.add_argument("--job-timeout", type=float, default=DEFAULT_JOB_TIMEOUT)
    serve.add_argument("--worker-memory-mb", type=int, default=DEFAULT_WORKER_MEMORY_MB)
    serve.add_argument("--worker-cpu-seconds", type=float)
    serve.add_argument("--max-pending-jobs", type=int, default=DEFAULT_PENDING_JOBS)
    serve.add_argument("--max-storage-bytes", type=int)
    serve.add_argument("--max-result-bytes", type=int)
    serve.add_argument("--retention-seconds", type=int)
    serve.add_argument("--metrics", action="store_true", help="Expose job counts on /metrics")
    for command in (parse, prepare, serve):
        command.add_argument("--cache-dir", type=Path)
        command.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
        command.add_argument(
            "--offline", action="store_true", default=os.environ.get("TRUEPARSE_OFFLINE") == "1"
        )
    args = parser.parse_args()
    if args.command == "inspect":
        try:
            with Parser(offline=True) as engine:
                result = engine.parse(args.file)
            print(result.coverage.model_dump_json(indent=2))
        except (TrueParseError, OSError) as error:
            print(str(error), file=sys.stderr)
            raise SystemExit(1) from None
        return
    if args.command == "jobs":
        from .jobs import JobStore

        if not (args.data_dir / "jobs.sqlite").is_file():
            parser.error("The selected data directory has no job database.")
        try:
            ids = JobStore(args.data_dir).cleanup(
                args.older_than_seconds, dry_run=args.dry_run, reuse_keys=args.reuse_expired_keys
            )
            print(json.dumps({"dry_run": args.dry_run, "jobs": ids}))
        except (OSError, ValueError) as error:
            parser.error(str(error))
        return
    if args.command == "modes":
        print(json.dumps(PRESETS, indent=2))
        return
    if args.command == "prepare":
        if args.no_xet:
            os.environ["HF_HUB_DISABLE_XET"] = "1"
        try:
            manager = ModelManager(args.cache_dir, device=args.device, offline=args.offline)
            for mode in args.modes:
                manager.prepare(mode, ocr_tier=args.tier)
                print(f"{mode}: ready")
        except (TrueParseError, ValueError) as error:
            parser.error(str(error))
        return
    if args.command == "serve":
        job_logger = logging.getLogger("trueparse.jobs")
        job_logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        job_logger.addHandler(handler)
        job_logger.propagate = False
        if not math.isfinite(args.job_timeout) or args.job_timeout <= 0:
            parser.error("--job-timeout must be a finite positive number")
        if args.worker_memory_mb <= 0:
            parser.error("--worker-memory-mb must be positive")
        if args.worker_cpu_seconds is not None and (
            not math.isfinite(args.worker_cpu_seconds) or args.worker_cpu_seconds <= 0
        ):
            parser.error("--worker-cpu-seconds must be finite and positive")
        if args.max_pending_jobs <= 0:
            parser.error("--max-pending-jobs must be positive")
        try:
            import uvicorn

            from .server import create_app
        except ImportError:
            parser.error("Install the server extra: pip install 'trueparse[server]'")
        app = create_app(
            args.data_dir,
            job_timeout=args.job_timeout,
            enabled_modes=args.enable_modes,
            cache_dir=args.cache_dir,
            device=args.device,
            offline=args.offline,
            worker_memory_mb=args.worker_memory_mb,
            worker_cpu_seconds=args.worker_cpu_seconds,
            max_pending_jobs=args.max_pending_jobs,
            max_storage_bytes=args.max_storage_bytes,
            max_result_bytes=args.max_result_bytes,
            retention_seconds=args.retention_seconds,
            enable_metrics=args.metrics,
        )
        uvicorn.run(app, host=args.host, port=args.port)
        return
    try:
        spec = ExportSpec(format=args.format, view=args.json_view, table_id=args.table_id)
        config = ParseConfig(
            tables=args.tables,
            table_headers=args.table_headers,
            image_assets=args.image_assets,
            ocr_engine=args.ocr_engine,
            ocr_tier=args.ocr_tier,
            ocr_runtime=args.ocr_runtime,
            ocr_precision=args.ocr_precision,
            ocr_rectify=not args.no_ocr_rectify,
            ocr_dpi=args.ocr_dpi,
        )
    except ValueError as error:
        parser.error(str(error))
    code = 0
    with Parser(
        config, device=args.device, cache_dir=args.cache_dir, offline=args.offline
    ) as engine:
        for index, (source, result) in enumerate(
            zip(args.files, engine.parse_many(args.files, mode=args.mode)), 1
        ):
            if isinstance(result, Exception):
                print(f"FAILED {source}: {result}", file=sys.stderr)
                code = 1
                continue
            suffix = {"markdown": ".md", "text": ".txt"}.get(args.format, f".{args.format}")
            output = args.output / f"{index:04d}-{Path(source).stem}{suffix}"
            try:
                result.export(spec, output)
            except (TrueParseError, OSError) as error:
                print(f"FAILED {source}: {error}", file=sys.stderr)
                code = 1
                continue
            print(f"{result.document.status.upper()} {source} -> {output}")
            if result.document.status != "complete" and code == 0:
                code = 2
    raise SystemExit(code)


if __name__ == "__main__":
    main()
