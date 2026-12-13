"""Document-scoped mode selection with lazy, reusable model resources."""

import hashlib
import json
import threading
from collections.abc import Iterable, Iterator
from pathlib import Path

from .backends.dispatch import build_backend
from .config import ParseConfig
from .exceptions import InputError, PartialResultError, TrueParseError
from .presets import Mode, validate_mode
from .result import ParseResult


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
        validate_mode(mode)
        # Serialize inference and eviction: optional model runtimes are not thread-safe.
        with self._lock:
            if self._closed:
                raise RuntimeError("Parser is closed")
            return self._parse(source, mode, page_numbers, self.config)

    def _parse_job(self, source, config, mode):
        """Worker handoff: reuse runtimes without mutating parser configuration."""
        validate_mode(mode)
        with self._lock:
            if self._closed:
                raise RuntimeError("Parser is closed")
            return self._parse(source, mode, None, config)

    def _parse(self, source, mode, page_numbers, config):
        try:
            config.validate_for_mode(mode)
        except ValueError as error:
            raise InputError(str(error)) from None
        if isinstance(source, bytes):
            content = source
        else:
            with Path(source).open("rb") as stream:
                content = stream.read(config.max_file_bytes + 1)
        if len(content) > config.max_file_bytes or not content.startswith(b"%PDF-"):
            raise InputError("Input must be a PDF within max_file_bytes.")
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
        manifests = [profile.inventory() for profile in profiles.values()]
        result.document.manifest.update(
            {
                "mode": mode,
                "backend": backend_id,
                "backend_version": "3" if mode in {"docling", "paddleocr", "glmocr"} else "2",
                "model_family": "none"
                if mode == "native"
                else "document_pipeline"
                if mode in {"docling", "paddleocr", "glmocr"}
                else "specialized",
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
        )
        if partial or (config.errors == "strict" and result.document.status != "complete"):
            raise PartialResultError(result)
        return result

    def parse_many(
        self, sources: Iterable[str | Path | bytes], *, mode: Mode = "native"
    ) -> Iterator[ParseResult | Exception]:
        validate_mode(mode)
        for source in sources:
            try:
                yield self.parse(source, mode=mode)
            except (TrueParseError, OSError) as error:
                yield error
