"""Command line interface sharing the document-scoped mode contract."""

import argparse
import json
import math
import os
from pathlib import Path

from .api import Parser
from .config import ExportSpec, ParseConfig
from .exceptions import TrueParseError
from .limits import (
    DEFAULT_JOB_TIMEOUT,
    DEFAULT_PENDING_JOBS,
    DEFAULT_WORKER_MEMORY_MB,
)
from .models import ModelManager
from .presets import PRESETS


def main():
    parser = argparse.ArgumentParser(prog="trueparse")
    commands = parser.add_subparsers(dest="command", required=True)
    parse = commands.add_parser("parse", help="Parse PDFs; omitted mode always means native")
    parse.add_argument("files", nargs="+")
    parse.add_argument("--mode", choices=list(PRESETS), default="native")
    parse.add_argument("--format", choices=["json", "markdown"], default="json")
    parse.add_argument("--json-view", choices=["layout", "structured", "text"])
    parse.add_argument("--tables", choices=["off", "ruled"], default="ruled")
    parse.add_argument("--table-headers", choices=["off", "conservative"], default="conservative")
    parse.add_argument(
        "--image-assets", choices=["off", "metadata", "embedded"], default="metadata"
    )
    parse.add_argument("--output", type=Path, default=Path("output"))
    prepare = commands.add_parser("prepare", help="Optional model prefetch for offline deployment")
    prepare.add_argument("modes", nargs="+", choices=list(PRESETS))
    commands.add_parser("modes", help="List parsing presets")
    serve = commands.add_parser("serve", help="Run the supervised background-job API")
    serve.add_argument("--data-dir", type=Path, default=Path(".trueparse"))
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument(
        "--enable-modes",
        nargs="+",
        choices=list(PRESETS),
        default=os.environ.get("TRUEPARSE_ENABLED_MODES", "native").split(","),
    )
    serve.add_argument("--job-timeout", type=float, default=DEFAULT_JOB_TIMEOUT)
    serve.add_argument("--worker-memory-mb", type=int, default=DEFAULT_WORKER_MEMORY_MB)
    serve.add_argument("--max-pending-jobs", type=int, default=DEFAULT_PENDING_JOBS)
    for command in (parse, prepare, serve):
        command.add_argument("--cache-dir", type=Path)
        command.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
        command.add_argument(
            "--offline", action="store_true", default=os.environ.get("TRUEPARSE_OFFLINE") == "1"
        )
    args = parser.parse_args()
    if args.command == "modes":
        print(json.dumps(PRESETS, indent=2))
        return
    if args.command == "prepare":
        try:
            manager = ModelManager(args.cache_dir, device=args.device, offline=args.offline)
            for mode in args.modes:
                manager.prepare(mode)
                print(f"{mode}: ready")
        except (TrueParseError, ValueError) as error:
            parser.error(str(error))
        return
    if args.command == "serve":
        if not math.isfinite(args.job_timeout) or args.job_timeout <= 0:
            parser.error("--job-timeout must be a finite positive number")
        if args.worker_memory_mb <= 0:
            parser.error("--worker-memory-mb must be positive")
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
            max_pending_jobs=args.max_pending_jobs,
        )
        uvicorn.run(app, host=args.host, port=args.port)
        return
    try:
        spec = ExportSpec(format=args.format, view=args.json_view)
        config = ParseConfig(
            tables=args.tables,
            table_headers=args.table_headers,
            image_assets=args.image_assets,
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
                print(f"FAILED {source}: {result}")
                code = 1
                continue
            suffix = {"json": ".json", "markdown": ".md"}[args.format]
            output = args.output / f"{index:04d}-{Path(source).stem}{suffix}"
            result.export(spec, output)
            print(f"{result.document.status.upper()} {source} -> {output}")
            if result.document.status != "complete" and code == 0:
                code = 2
    raise SystemExit(code)
