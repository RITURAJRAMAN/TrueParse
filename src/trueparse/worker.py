"""Persistent private worker; request completion is atomic and attempt-specific."""

import json
import os
import sys
import threading

import psutil

from .api import Parser
from .config import ExportSpec, ParseConfig
from .exceptions import PartialResultError
from .jobs import JobStore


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
            completion = store.root / job["id"] / f"complete-{job['attempt']}.json"
            try:
                if parser is None:
                    parser = Parser(
                        cache_dir=request["cache_dir"], device=request["device"], offline=True
                    )
                config = ParseConfig.model_validate_json(job["options"])
                try:
                    result = parser._parse_job(
                        store.root / job["id"] / "source.pdf", config, job["mode"]
                    )
                except PartialResultError as error:
                    result = error.result
                result.export(ExportSpec(), store.root / job["id"] / result_name)
                state = result.document.status
                payload = {"state": "succeeded" if state == "complete" else state, "result": True}
            except Exception as error:
                payload = {"state": "failed", "error": f"EXTRACTION_FAILED:{type(error).__name__}"}
            temporary = completion.with_suffix(".tmp")
            temporary.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(temporary, completion)
    finally:
        if parser:
            parser.close()


if __name__ == "__main__":
    main()
