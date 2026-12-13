import os
import tempfile
from pathlib import Path

from .config import ExportSpec
from .ir import Document


class ParseResult:
    def __init__(self, document: Document):
        self.document = document

    def render(self, spec: ExportSpec | None = None) -> str:
        from .exporters import render

        return render(self.document, spec or ExportSpec())

    def export(self, spec: ExportSpec, destination: str | Path) -> Path:
        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=target.parent, prefix=".trueparse-")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as output:
                output.write(self.render(spec))
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, target)
        finally:
            Path(temporary).unlink(missing_ok=True)
        return target
