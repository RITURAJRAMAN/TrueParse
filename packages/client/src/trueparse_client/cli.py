import argparse
import json
import math
from pathlib import Path

from .client import TrueParseClient


def main():
    parser = argparse.ArgumentParser(prog="trueparse-client")
    parser.add_argument("file", type=Path)
    parser.add_argument("--wait-timeout", type=float, default=3600, metavar="SECONDS")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, default=Path("result.json"))
    parser.add_argument("--idempotency-key")
    parser.add_argument(
        "--mode",
        choices=["native", "glmocr", "paddleocr", "zeroocr", "docling", "auto"],
        default="native",
    )
    args = parser.parse_args()
    if not math.isfinite(args.wait_timeout) or args.wait_timeout <= 0:
        parser.error("--wait-timeout must be finite and positive")
    with TrueParseClient(args.base_url) as client:
        job_id = client.submit(args.file, mode=args.mode, idempotency_key=args.idempotency_key)[
            "id"
        ]
        print(f"Submitted job {job_id}", flush=True)
        try:
            job = client.wait(job_id, timeout=args.wait_timeout)
        except TimeoutError as error:
            parser.exit(1, f"{error} Job: {job_id}\n")
        if job["state"] not in {"succeeded", "partial"}:
            parser.exit(1, f"Job {job['id']} ended as {job['state']}.\n")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(client.result(job["id"]), indent=2), encoding="utf-8")
        parser.exit(0 if job["state"] == "succeeded" else 2)
