"""Real, local model runtimes. Provisioning is intentionally separate from inference."""

import importlib
import math

from ..exceptions import BackendUnavailableError


class DocLayoutDetector:
    def __init__(self, profile):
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
        # Legacy detector checkpoints contain model classes. Allow only expected namespaces.
        allowed = []
        if hasattr(torch.serialization, "get_unsafe_globals_in_checkpoint"):
            for name in torch.serialization.get_unsafe_globals_in_checkpoint(path):
                module, symbol = name.rsplit(".", 1)
                if not (
                    module.startswith("torch.nn.")
                    or module.startswith("doclayout_yolo.nn.")
                    or name
                    in {
                        "collections.OrderedDict",
                        "builtins.set",
                        "argparse.Namespace",
                        "doclayout_yolo.utils.IterableSimpleNamespace",
                        "doclayout_yolo.utils.loss.BboxLoss",
                        "doclayout_yolo.utils.loss.v8DetectionLoss",
                        "doclayout_yolo.utils.loss.v10DetectLoss",
                        "doclayout_yolo.utils.tal.TaskAlignedAssigner",
                    }
                ):
                    raise BackendUnavailableError(f"Unapproved checkpoint class: {name}")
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
