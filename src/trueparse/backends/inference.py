"""Real, local model runtimes. Provisioning is intentionally separate from inference."""

import importlib
import math
import os
import tempfile
from pathlib import Path
from threading import Lock

from ..exceptions import BackendUnavailableError

_yolo_config = None
_yolo_config_lock = Lock()

# Exact globals required by the pinned DocLayout-YOLO checkpoint.
_CHECKPOINT_GLOBALS = {
    "doclayout_yolo.nn.modules.block.Attention",
    "doclayout_yolo.nn.modules.block.Bottleneck",
    "doclayout_yolo.nn.modules.block.C2f",
    "doclayout_yolo.nn.modules.block.C2fCIB",
    "doclayout_yolo.nn.modules.block.CIB",
    "doclayout_yolo.nn.modules.block.DFL",
    "doclayout_yolo.nn.modules.block.PSA",
    "doclayout_yolo.nn.modules.block.SCDown",
    "doclayout_yolo.nn.modules.block.SPPF",
    "doclayout_yolo.nn.modules.conv.Concat",
    "doclayout_yolo.nn.modules.conv.Conv",
    "doclayout_yolo.nn.modules.g2l_crm.DilatedBlock",
    "doclayout_yolo.nn.modules.g2l_crm.DilatedBottleneck",
    "doclayout_yolo.nn.modules.g2l_crm.G2L_CRM",
    "doclayout_yolo.nn.modules.head.v10Detect",
    "doclayout_yolo.nn.tasks.YOLOv10DetectionModel",
    "doclayout_yolo.utils.IterableSimpleNamespace",
    "doclayout_yolo.utils.loss.BboxLoss",
    "doclayout_yolo.utils.loss.v10DetectLoss",
    "doclayout_yolo.utils.loss.v8DetectionLoss",
    "doclayout_yolo.utils.tal.TaskAlignedAssigner",
    "torch.nn.modules.activation.SiLU",
    "torch.nn.modules.batchnorm.BatchNorm2d",
    "torch.nn.modules.container.ModuleList",
    "torch.nn.modules.container.Sequential",
    "torch.nn.modules.conv.Conv2d",
    "torch.nn.modules.linear.Identity",
    "torch.nn.modules.loss.BCEWithLogitsLoss",
    "torch.nn.modules.pooling.MaxPool2d",
    "torch.nn.modules.upsampling.Upsample",
}


class DocLayoutDetector:
    def __init__(self, profile):
        global _yolo_config
        with _yolo_config_lock:
            if "YOLO_CONFIG_DIR" not in os.environ:
                worker_scratch = os.environ.get("TRUEPARSE_WORKER_SCRATCH")
                if worker_scratch:
                    config_dir = Path(worker_scratch) / "yolo-config"
                    config_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
                else:
                    _yolo_config = tempfile.TemporaryDirectory(prefix="trueparse-yolo-")
                    config_dir = Path(_yolo_config.name)
                os.environ["YOLO_CONFIG_DIR"] = str(config_dir)
        import torch

        from .doclayout import SingleLabelYOLOv10

        if not profile.checkpoint:
            raise BackendUnavailableError("DocLayout-YOLO requires a checkpoint filename")
        path = (profile.root / profile.checkpoint).resolve()
        if not path.is_relative_to(profile.root.resolve()):
            raise BackendUnavailableError("Checkpoint escaped model root")
        if not path.is_file():
            raise BackendUnavailableError("Required local detector checkpoint is missing")
        self.device = (
            "cuda" if profile.device == "auto" and torch.cuda.is_available() else profile.device
        )
        if self.device == "auto":
            self.device = "cpu"
        allowed = []
        for name in torch.serialization.get_unsafe_globals_in_checkpoint(path):
            if name not in _CHECKPOINT_GLOBALS:
                raise BackendUnavailableError(f"Unapproved checkpoint class: {name}")
            module, symbol = name.rsplit(".", 1)
            allowed.append(getattr(importlib.import_module(module), symbol))
        with torch.serialization.safe_globals(allowed):
            self.model = SingleLabelYOLOv10(str(path))

    def detect(self, image):
        result = self.model.predict(
            image, imgsz=1024, conf=0.25, device=self.device, verbose=False
        )[0]
        regions = [
            {"label": result.names[int(label)], "bbox": bbox, "score": score}
            for bbox, label, score in zip(
                result.boxes.xyxy.cpu().tolist(),
                result.boxes.cls.cpu().tolist(),
                result.boxes.conf.cpu().tolist(),
            )
            if all(math.isfinite(value) for value in bbox)
            and bbox[2] > bbox[0]
            and bbox[3] > bbox[1]
        ]
        return sorted(regions, key=lambda region: (region["bbox"][1], region["bbox"][0]))

    def close(self):
        import gc

        import torch

        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
