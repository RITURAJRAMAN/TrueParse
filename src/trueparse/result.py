import os
import tempfile
from collections import Counter
from pathlib import Path

from .config import ExportSpec
from .exceptions import ExportError, PartialResultError, ResourceLimitError
from .ir import BackendProvenance, Document, ExtractionCoverage, Issue, ProcessingStatistics
from .issues import IssueSeverity


class ParseResult:
    def __init__(self, document: Document):
        self.document = document
        self._parse_seconds: float | None = None

    @property
    def status(self) -> str:
        return self.document.status

    @property
    def issues(self) -> list[Issue]:
        return [*self.document.issues, *(i for page in self.document.pages for i in page.issues)]

    @property
    def coverage(self) -> ExtractionCoverage:
        doc = self.document
        statuses = {p.index + 1: p.status for p in doc.pages}
        requested = doc.selected_page_numbers
        return ExtractionCoverage(
            scope=doc.extraction_scope,
            requested_pages=requested,
            complete_pages=[n for n in requested if statuses.get(n) == "complete"],
            partial_pages=[n for n in requested if statuses.get(n) == "partial"],
            failed_pages=[n for n in requested if statuses.get(n) == "failed"],
            missing_pages=[n for n in requested if n not in statuses],
        )

    @property
    def statistics(self) -> ProcessingStatistics:
        counts = Counter(issue.severity for issue in self.issues)
        return ProcessingStatistics(
            issue_counts={level: counts[level] for level in IssueSeverity},
            parse_seconds=self._parse_seconds,
        )

    @property
    def provenance(self) -> BackendProvenance:
        return BackendProvenance(
            source_sha256=self.document.source_sha256,
            provider_schema=self.document.provider_schema,
            manifest=self.document.manifest,
        )

    def _check_policy(self, config):
        if config.errors == "strict" and self.status != "complete":
            raise PartialResultError(self)
        return self

    def render(self, spec: ExportSpec | None = None) -> str:
        from .exporters import render

        return render(self.document, spec or ExportSpec())

    def export(
        self, spec: ExportSpec, destination: str | Path, *, max_bytes: int | None = None
    ) -> Path:
        from .exporters import iter_export, render_workbook

        target = Path(destination)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(dir=target.parent, prefix=".trueparse-")
            try:
                with os.fdopen(fd, "wb") as output:
                    written = 0
                    chunks = (
                        (render_workbook(self.document, spec),)
                        if spec.format == "xlsx"
                        else (chunk.encode("utf-8") for chunk in iter_export(self.document, spec))
                    )
                    for data in chunks:
                        written += len(data)
                        if max_bytes is not None and written > max_bytes:
                            raise ResourceLimitError("Result exceeds its storage budget.")
                        output.write(data)
                    output.flush()
                    os.fsync(output.fileno())
                os.replace(temporary, target)
            finally:
                Path(temporary).unlink(missing_ok=True)
        except ExportError:
            raise
        except OSError as error:
            raise ExportError(f"Could not write the requested export: {error}") from error
        return target
