"""Bounded sustained-job check. Retains all artifacts under the selected directory."""

import argparse
import hashlib
import json
import statistics
import time
import uuid
from pathlib import Path

from trueparse import ParseConfig
from trueparse.jobs import TERMINAL, JobStore, JobWorker
from trueparse.models import ModelManager
from trueparse.presets import PRESETS
from trueparse.processes import process_tree_rss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--jobs", type=int, default=40)
    parser.add_argument("--mode", choices=list(PRESETS), default="native")
    parser.add_argument("--data-dir", type=Path, default=Path("output/soak"))
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    ModelManager(args.cache_dir).prepare(args.mode)
    root = args.data_dir / uuid.uuid4().hex
    store = JobStore(root, enabled_modes=[args.mode], max_pending_jobs=10)
    worker = JobWorker(store, cache_dir=args.cache_dir, timeout=600)
    source = args.pdf.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    samples, states, pids = [], [], set()
    started = time.monotonic()
    worker.start()
    try:
        for offset in range(0, args.jobs, 10):
            jobs = []
            for index in range(offset, min(offset + 10, args.jobs)):
                key = f"soak-{index}"
                job = store.submit(
                    [(args.pdf.name, source)], ParseConfig(), mode=args.mode, idempotency_key=key
                )
                retry = store.submit(
                    [(args.pdf.name, source)], ParseConfig(), mode=args.mode, idempotency_key=key
                )
                assert retry["id"] == job["id"]
                jobs.append(job)
            for job in jobs:
                deadline = time.monotonic() + 650
                while store.get(job["id"])["state"] not in TERMINAL:
                    if time.monotonic() > deadline:
                        raise AssertionError("Worker failed to finish within its deadline")
                    time.sleep(0.1)
                state = store.get(job["id"])["state"]
                assert state in {"succeeded", "partial"}, store.get(job["id"])
                result = store.result(job["id"])
                assert result["source_sha256"] == digest
                assert result["manifest"]["mode"] == args.mode
                states.append(state)
                pids.add(worker.child.pid)
                samples.append(process_tree_rss(worker.child.pid))
            print(
                f"Completed {len(states)}/{args.jobs}; worker RSS {samples[-1] / 1024**2:.1f} MiB",
                flush=True,
            )
    finally:
        worker.stop()
    summary = {
        "jobs": len(states),
        "mode": args.mode,
        "elapsed_seconds": time.monotonic() - started,
        "worker_processes": len(pids),
        "partial_results": states.count("partial"),
        "rss_peak_bytes": max(samples),
        "rss_first_bytes": samples[0],
        "rss_last_bytes": samples[-1],
        "rss_scope": "worker process tree including interpreter launchers",
        "rss_last_10_median_bytes": statistics.median(samples[-10:]),
        "duplicate_submissions_created": 0,
        "rss_samples_bytes": samples,
        "limitations": "Finite execution check, not proof of leak-free operation or extraction accuracy",
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {**summary, "rss_samples_bytes": "see summary.json", "directory": str(root)}, indent=2
        )
    )


if __name__ == "__main__":
    main()
