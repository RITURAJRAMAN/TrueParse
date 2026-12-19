"""Persistent private worker; request completion is atomic and attempt-specific."""

import json
import os
import sys
import threading
from contextlib import nullcontext

import psutil

from .api import Parser
from .config import ExportSpec, ParseConfig, upgrade_saved_options
from .exceptions import PartialResultError
from .jobs import JobStore
from .storage import checked_path, job_directory, remaining_bytes
from .worker_isolation import configure_worker, job_scratch


def watch_parent():
    try:
        parent = psutil.Process(int(sys.argv[2]))
        identity = float(sys.argv[3])
    except psutil.Error:
        os._exit(1)
    while True:
        try:
            if (
                not parent.is_running()
                or parent.create_time() != identity
                or parent.status() == psutil.STATUS_ZOMBIE
            ):
                os._exit(1)
        except psutil.Error:
            os._exit(1)
        threading.Event().wait(1)


def main():
    configure_worker()
    store = JobStore(sys.argv[1])
    threading.Thread(target=watch_parent, daemon=True).start()
    parser = None
    try:
        for line in sys.stdin:
            request = json.loads(line)
            job = store.get(request["id"])
            result_name = f"result-{job['attempt']}.json"
            if request["result"] != result_name:
                raise ValueError("Stale attempt")
            directory = job_directory(store.root, job["id"])
            completion = checked_path(
                directory / f"complete-{job['attempt']}.json", missing_ok=True
            )
            try:
                if parser is None:
                    parser = Parser(
                        cache_dir=request["cache_dir"], device=request["device"], offline=True
                    )
                config = ParseConfig.model_validate(
                    upgrade_saved_options(json.loads(job["options"]))
                )
                try:
                    with job_scratch():
                        result = parser._parse_job(
                            checked_path(directory / "source.pdf"), config, job["mode"]
                        )
                except PartialResultError as error:
                    result = error.result
                quota = request.get("max_storage_bytes")
                limit = request.get("max_result_bytes")
                with store.connect() if quota is not None else nullcontext() as db:
                    if db is not None:
                        db.execute("BEGIN IMMEDIATE")
                        available = remaining_bytes(store.root, quota)
                        limit = available if limit is None else min(limit, available)
                    result.export(
                        ExportSpec(),
                        checked_path(directory / result_name, missing_ok=True),
                        max_bytes=limit,
                    )
                state = result.document.status
                payload = {"state": "succeeded" if state == "complete" else state, "result": True}
            except Exception as error:
                payload = {"state": "failed", "error": f"EXTRACTION_FAILED:{type(error).__name__}"}
            temporary = completion.with_suffix(".tmp")
            with temporary.open("x", encoding="utf-8") as output:
                json.dump(payload, output)
            os.replace(temporary, completion)
    finally:
        if parser:
            parser.close()


if __name__ == "__main__":
    main()
