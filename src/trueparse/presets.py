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
    "pp-doclayout-v3-onnx": ModelDefinition(
        "PaddlePaddle/PP-DocLayoutV3_onnx",
        "46bbdf188bb0a772c08aed74882ce7e51a8f1ea6",
        "Apache-2.0",
        "inference.onnx",
    ),
    "pp-lcnet-doc-ori-onnx": ModelDefinition(
        "PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx",
        "7330ab7039123e46af2dc03154b9969aa412c61d",
        "Apache-2.0",
        "inference.onnx",
    ),
    "paddleocr-vl-1.6": ModelDefinition(
        "PaddlePaddle/PaddleOCR-VL-1.6",
        "132c45f52c0a26ed5a6b2f6bd8e3985794cc27dd",
        "Apache-2.0",
        "model.safetensors",
    ),
}
PRESETS = {
    "native": (),
    "ocr": ("pp-doclayout-v3-onnx", "pp-lcnet-doc-ori-onnx", "ocr-cpu"),
}
PARSE_MODES = tuple(PRESETS)


def validate_mode(mode):
    if not isinstance(mode, str) or mode not in PARSE_MODES:
        raise InputError("mode must be one of: " + ", ".join(PARSE_MODES))
    return mode
