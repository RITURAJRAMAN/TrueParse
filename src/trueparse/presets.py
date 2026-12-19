"""Public modes and their pinned model inventories; importing performs no I/O."""

from dataclasses import dataclass
from typing import Literal

from .exceptions import InputError

Mode = Literal["native", "glmocr", "paddleocr", "zeroocr", "docling", "auto"]


@dataclass(frozen=True)
class ModelDefinition:
    repository: str
    revision: str
    license: str
    checkpoint: str | None = None


MODELS = {
    "doclayout-yolo": ModelDefinition(
        "juliozhao/DocLayout-YOLO-DocStructBench",
        "8c3299a30b8ff29a1503c4431b035b93220f7b11",
        "AGPL-3.0",
        "doclayout_yolo_docstructbench_imgsz1024.pt",
    ),
}
PRESETS = {
    "native": (),
    "docling": ("docling",),
    "glmocr": ("glmocr_pipeline",),
    "paddleocr": ("paddleocr_pipeline",),
    "zeroocr": ("doclayout-yolo",),
}
PARSE_MODES = (*PRESETS, "auto")


def validate_mode(mode):
    if not isinstance(mode, str) or mode not in PARSE_MODES:
        raise InputError("mode must be one of: " + ", ".join(PARSE_MODES))
    return mode
