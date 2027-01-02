"""Compare offline text extraction on fixed inputs. Run once per backend."""

import argparse
import hashlib
import json
import platform
import threading
import time
from pathlib import Path

import psutil

from trueparse import ExportSpec, Parser
from trueparse.config import upgrade_saved_options
from trueparse.presets import PARSE_MODES


def measure(parser, source, mode, pages):
    process = psutil.Process()
    peak = process.memory_info().rss
    done = threading.Event()

    def sample():
        nonlocal peak
        while not done.wait(0.02):
            peak = max(peak, process.memory_info().rss)

    thread = threading.Thread(target=sample)
    thread.start()
    try:
        start = time.perf_counter()
        result = parser.parse(source, mode=mode, page_numbers=pages)
        seconds = time.perf_counter() - start
    finally:
        done.set()
        thread.join()
    peak = max(peak, process.memory_info().rss)
    data = json.loads(result.render(ExportSpec(view="text")))
    texts = {str(page["index"] + 1): page["text"] for page in data["pages"]}
    return {
        "seconds": seconds,
        "sampled_process_peak_rss": peak,
        "status": data["status"],
        "manifest": data["manifest"],
        "text_hashes": {
            key: hashlib.sha256(text.encode()).hexdigest() for key, text in texts.items()
        },
    }, texts


def benchmark(source, mode, pages, cache, truth):
    runs = {}
    with Parser(offline=True, cache_dir=cache) as parser:
        for label in ("first", "reused"):
            run, texts = measure(parser, source, mode, pages)
            if truth is not None:
                if set(truth) != set(texts):
                    raise ValueError("Reference must cover exactly the extracted pages")
                run["exact_matches"] = sum(texts[k] == truth[k] for k in texts)
            runs[label] = run
    return runs


def compare(previous, current):
    default = {
        "ocr_engine": "auto",
        "ocr_tier": "small",
        "ocr_runtime": "auto",
        "ocr_precision": "fp32",
        "ocr_dpi": 150,
        "ocr_workers": 0,
        "ocr_rectify": True,
        "force_ocr": False,
    }
    if {**default, **upgrade_saved_options(previous["config"])} != {
        **default,
        **upgrade_saved_options(current["config"]),
    }:
        raise ValueError("Incompatible benchmark: config")
    for key in ("mode", "pages", "references"):
        if previous[key] != current[key]:
            raise ValueError(f"Incompatible benchmark: {key}")
    old, new = previous["documents"], current["documents"]
    if old.keys() != new.keys():
        raise ValueError("Corpus changed")
    differences = {}
    for digest, runs in new.items():
        differences[digest] = {}
        for label, run in runs.items():
            before = old[digest][label]
            left, right = before["text_hashes"], run["text_hashes"]
            differences[digest][label] = {
                "changed_pages": sorted(
                    (k for k in left.keys() | right.keys() if left.get(k) != right.get(k)), key=int
                ),
                "status_changed": before["status"] != run["status"],
                **{
                    f"{key}_delta": run[key] - before[key]
                    for key in ("seconds", "sampled_process_peak_rss", "exact_matches")
                    if key in run
                },
            }
    return differences


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sources", nargs="+", type=Path)
    cli.add_argument("--mode", choices=PARSE_MODES, default="native")
    cli.add_argument("--pages", type=int, nargs="+")
    cli.add_argument("--cache", type=Path, default=Path(".models"))
    cli.add_argument("--baseline", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    with Parser(offline=True, cache_dir=args.cache) as parser:
        config = parser.config.model_dump(mode="json")
    report = {
        "mode": args.mode,
        "pages": args.pages,
        "config": config,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "references": {},
        "documents": {},
    }
    for source in args.sources:
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        reference = source.with_suffix(".truth.json")
        truth = None
        if reference.exists():
            raw = reference.read_bytes()
            report["references"][digest] = hashlib.sha256(raw).hexdigest()
            truth = json.loads(raw)
        report["documents"][digest] = benchmark(source, args.mode, args.pages, args.cache, truth)
    if args.baseline:
        report["comparison"] = compare(json.loads(args.baseline.read_bytes()), report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2)


if __name__ == "__main__":
    main()
