"""Public modes and their pinned model inventories; importing performs no I/O."""

from dataclasses import dataclass
from typing import Literal

from .exceptions import InputError

Mode = Literal["native", "ocr"]


@dataclass(frozen=True)
class ModelDefinition:
    repository: str
    revision: str
    license: str
    checkpoint: str | None = None


MODELS = {
    "pp-doclayout-v4-int8-onnx": ModelDefinition(
        "stefanj0/PP-DocLayoutV4-int8-onnx",
        "239d33140715256e6b41dc2b990396f4e903e8e8",
        "Apache-2.0",
        "PP-DocLayoutV4-int8-v2.onnx",
    ),
    "pp-doclayout-v4-onnx": ModelDefinition(
        "PaddlePaddle/PP-DocLayoutV4_onnx",
        "beb3488e0d7f3a3610d5dc9c2277de8fbdf40d1c",
        "Apache-2.0",
        "inference.onnx",
    ),
    "paddleocr-vl-1.8": ModelDefinition(
        "PaddlePaddle/PaddleOCR-VL-1.8",
        "7ce6ff8e4aac449e61f6086641912161b09216ae",
        "Apache-2.0",
        "model.safetensors",
    ),
}
PRESETS = {
    "native": (),
    "ocr": ("pp-doclayout-v4-int8-onnx", "ocr-cpu"),
}
PARSE_MODES = tuple(PRESETS)


def validate_mode(mode):
    if not isinstance(mode, str) or mode not in PARSE_MODES:
        raise InputError("mode must be one of: " + ", ".join(PARSE_MODES))
    return mode
