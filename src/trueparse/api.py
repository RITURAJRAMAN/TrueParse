"""Document-scoped mode selection with lazy, reusable model resources."""

import hashlib
import json
import threading
import time
from collections.abc import Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import closing
from itertools import islice
from multiprocessing import get_context
from pathlib import Path

from .backends.dispatch import build_backend
from .config import ParseConfig
from .exceptions import InputError, PartialResultError, TrueParseError
from .input import read_pdf, validate_selection
from .presets import Mode, validate_mode
from .result import ParseResult
from .status import account_for_selection


def _parse_native_in_process(source, config):
    try:
        with Parser(config, offline=True) as parser:
            return parser.parse(source)
    except (TrueParseError, OSError) as error:
        return error


class Parser:
    def __init__(
        self, config: ParseConfig | None = None, *, device="auto", cache_dir=None, offline=False
    ):
        from .models import ModelManager, RuntimeCache

        self.config = config or ParseConfig()
        self._manager = ModelManager(cache_dir, device=device, offline=offline)
        self._cache = RuntimeCache()
        self._lock = threading.RLock()
        self._closed = False

    def __enter__(self):
        if self._closed:
            raise RuntimeError("Parser is closed")
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        with self._lock:
            try:
                self._cache.close()
            finally:
                self._closed = True

    def parse(
        self,
        source: str | Path | bytes,
        *,
        mode: Mode = "native",
        page_numbers: list[int] | None = None,
    ) -> ParseResult:
        # Serialize inference and eviction: optional model runtimes are not thread-safe.
        with self._lock:
            if self._closed:
                raise RuntimeError("Parser is closed")
            return self._parse(source, mode, page_numbers, self.config)

    def _parse_job(self, source, config, mode):
        """Worker handoff: reuse runtimes without mutating parser configuration."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Parser is closed")
            return self._parse(source, mode, None, config)

    def _parse(self, source, mode, page_numbers, config):
        started = time.perf_counter()
        config.validate_for_mode(mode)
        validate_selection(page_numbers)
        content = read_pdf(source, config.max_file_bytes)
        backend, backend_id, profiles = build_backend(mode, config, self._manager, self._cache)
        partial = False
        try:
            result = backend.parse(content, page_numbers=page_numbers)
        except PartialResultError as error:
            result, partial = error.result, True
        except Exception:
            if mode != "native":
                self._cache.close()
            raise
        if result.document.source_sha256 != hashlib.sha256(content).hexdigest():
            raise InputError("Backend returned a result for a different source document.")
        account_for_selection(result.document, page_numbers)
        manifests = [profile.inventory() for profile in profiles.values()]
        effective_backend = (
            "native" if mode == "ocr" and result.document.provider_schema is None else backend_id
        )
        manifest_update = {
            "mode": mode,
            "backend": effective_backend,
            "backend_version": "5" if mode == "ocr" else "2",
            "model_family": "unified_ocr" if mode == "ocr" else "none",
            "model_manifests": json.dumps([m.fingerprint() for m in manifests]),
            "model_components": json.dumps(
                [
                    {
                        "model_id": m.model_id,
                        "revision": m.revision,
                        "license": m.license,
                        "manifest_sha256": m.fingerprint(),
                    }
                    for m in manifests
                ]
            ),
        }
        if mode == "ocr":
            manifest_update["ocr_tier"] = config.ocr_tier
            manifest_update["ocr_runtime"] = (
                "native" if effective_backend == "native" else config.ocr_runtime
            )
            manifest_update["ocr_precision"] = config.ocr_precision
        result.document.manifest.update(manifest_update)
        result._parse_seconds = time.perf_counter() - started
        if partial:
            raise PartialResultError(result)
        return result._check_policy(config)

    def parse_many(
        self,
        sources: Iterable[str | Path | bytes],
        *,
        mode: Mode = "native",
        workers: int = 1,
        ordered: bool = True,
    ) -> Iterator[ParseResult | Exception]:
        validate_mode(mode)
        if type(workers) is not int or not 1 <= workers <= 32:
            raise ValueError("workers must be between 1 and 32")
        if workers > 1:
            if mode != "native":
                raise ValueError("Parallel batch processing is available for native mode only.")
            with self._lock:
                if self._closed:
                    raise RuntimeError("Parser is closed")
                config = self.config
            yield from self._parallel_native(sources, config, workers, ordered)
            return
        for source in sources:
            try:
                yield self.parse(source, mode=mode)
            except (TrueParseError, OSError) as error:
                yield error

    @staticmethod
    def _parallel_native(sources, config, workers, ordered):
        source_iter = iter(sources)
        executor = ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"))
        pending = {}
        try:
            for source in islice(source_iter, workers):
                pending[executor.submit(_parse_native_in_process, source, config)] = None
            while pending:
                ready = (
                    [next(iter(pending))]
                    if ordered
                    else wait(pending, return_when=FIRST_COMPLETED).done
                )
                for future in ready:
                    del pending[future]
                    yield future.result()
                    for source in islice(source_iter, 1):
                        pending[executor.submit(_parse_native_in_process, source, config)] = None
        finally:
            executor.shutdown(wait=True, cancel_futures=True)

    def iter_pages(self, source, *, page_numbers: list[int] | None = None):
        """Stream native page records with page-local reconstruction."""
        from .backends.native import NativeBackend

        with self._lock:
            if self._closed:
                raise RuntimeError("Parser is closed")
            config = self.config
        validate_selection(page_numbers)
        with closing(NativeBackend(config).iter_pages(source, page_numbers=page_numbers)) as pages:
            yield from pages
