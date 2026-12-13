"""Run the real PDFs through the durable batch worker and save review artifacts.

Execution/consistency diagnostics, not ground-truth accuracy measurements.
"""

import argparse
import json
import math
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pypdfium2 as pdfium

from trueparse import ExportSpec
from trueparse.config import ParseConfig
from trueparse.ir import Document
from trueparse.jobs import TERMINAL, JobStore, JobWorker
from trueparse.result import ParseResult


def inspect_pdf(source):
    with pdfium.PdfDocument(source) as pdf:
        return len(pdf)


def review_artifacts(source, document, target):
    result = ParseResult(document)
    for format, suffix in (("json", "json"), ("markdown", "md")):
        result.export(ExportSpec(format=format), target / f"document.{suffix}")
    nonempty = [page for page in document.pages if page.words]
    middle = next(
        (p for p in nonempty if p.index >= document.page_count // 2),
        nonempty[0] if nonempty else None,
    )
    selected = sorted({0, middle.index if middle else 0})
    samples = []
    with pdfium.PdfDocument(source) as pdf:
        for index in selected:
            page = pdf[index]
            bitmap = page.render(scale=1.4)
            image = bitmap.to_pil()
            image.save(target / f"page-{index + 1}.png")
            image.close()
            bitmap.close()
            textpage = page.get_textpage()
            reference = textpage.get_text_range()
            textpage.close()
            page.close()
            extracted = document.pages[index]
            plain = "\n".join(block.raw_text for block in extracted.blocks)
            (target / f"page-{index + 1}-comparison.json").write_text(
                json.dumps(
                    {
                        "page_number": index + 1,
                        "trueparse_text": plain,
                        "pdfium_reference_text": reference,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            samples.append(
                {
                    "page_number": index + 1,
                    "trueparse_chars": len(plain),
                    "pdfium_chars": len(reference),
                    "preview": f"page-{index + 1}.png",
                }
            )
    invalid_boxes = sum(
        not all(math.isfinite(v) for v in word.bbox)
        or word.bbox[2] < word.bbox[0]
        or word.bbox[3] < word.bbox[1]
        for page in document.pages
        for word in page.words
    )
    invalid_refs = sum(
        any(i < 0 or i >= len(page.words) for i in block.source_word_indices)
        for page in document.pages
        for block in page.blocks
    )
    return {
        "page_count": document.page_count,
        "pages_emitted": len(document.pages),
        "page_statuses": dict(Counter(page.status for page in document.pages)),
        "issue_counts": dict(
            Counter(issue.code for page in document.pages for issue in page.issues)
        ),
        "words": sum(len(page.words) for page in document.pages),
        "characters": sum(len(block.raw_text) for page in document.pages for block in page.blocks),
        "empty_pages": [page.index + 1 for page in document.pages if not page.words],
        "invalid_boxes": invalid_boxes,
        "invalid_word_refs": invalid_refs,
        "source_sha256": document.source_sha256,
        "samples": samples,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/InputPDF"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    sources = sorted(args.input.glob("*.pdf"))
    if not sources:
        parser.error("No PDFs found")
    args.output.mkdir(parents=True, exist_ok=False)
    inventory = [
        {"name": path.name, "bytes": path.stat().st_size, "reference_pages": inspect_pdf(path)}
        for path in sources
    ]
    config = ParseConfig()
    store = JobStore(args.output / "jobs")
    batch = store.submit([(path.name, path.read_bytes()) for path in sources], config, batch=True)
    worker = JobWorker(store, timeout=args.timeout)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": config.model_dump(),
        "job_timeout_seconds": args.timeout,
        "timing_note": (
            "Per-job seconds_observed are polling observations, affected by preview/export work. "
            "They are not precise comparative benchmarks. Wall time excludes inventory/upload."
        ),
        "batch_id": batch["id"],
        "documents": [],
    }
    initial = time.monotonic()
    started, completed = {}, set()
    worker.start()
    try:
        while len(completed) < len(sources):
            for index, job in enumerate(batch["jobs"]):
                state = store.get(job["id"])
                if state["state"] == "running" and job["id"] not in started:
                    started[job["id"]] = time.monotonic()
                    print(f"START {index + 1}/{len(sources)} {job['name']}", flush=True)
                if state["state"] in TERMINAL and job["id"] not in completed:
                    elapsed = time.monotonic() - started.get(job["id"], initial)
                    target = args.output / f"document-{index + 1:02d}"
                    target.mkdir()
                    entry = {
                        **inventory[index],
                        "job_state": state["state"],
                        "error": state["error"],
                        "seconds_observed": round(elapsed, 2),
                        "output_directory": target.name,
                    }
                    if state["result"]:
                        document = Document.model_validate(store.result(job["id"]))
                        entry.update(review_artifacts(sources[index], document, target))
                    report["documents"].append(entry)
                    completed.add(job["id"])
                    (args.output / "summary.json").write_text(
                        json.dumps(report, indent=2), encoding="utf-8"
                    )
                    print(f"DONE {json.dumps(entry)}", flush=True)
            time.sleep(0.2)
    finally:
        worker.stop()
    report["batch_state"] = store.batch(batch["id"])["state"]
    report["wall_seconds_including_review_exports"] = round(time.monotonic() - initial, 2)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"REPORT {args.output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
