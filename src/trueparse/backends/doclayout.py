"""Resolve a layout proposal's class before YOLOv10 ranks proposal/class pairs."""

from pathlib import Path

import torch
from doclayout_yolo import YOLOv10
from doclayout_yolo.models.yolov10.predict import YOLOv10DetectionPredictor
from doclayout_yolo.nn.tasks import guess_model_task
from doclayout_yolo.utils import DEFAULT_CFG_DICT, DEFAULT_CFG_KEYS


def single_label_proposals(predictions):
    """Keep each proposal's best class score; leave its coordinates unchanged."""
    if predictions.ndim != 3 or predictions.shape[1] <= 4:
        raise ValueError("Expected raw YOLOv10 [batch, 4 + classes, proposals] output")
    scores, labels = predictions[:, 4:, :].max(dim=1, keepdim=True)
    selected = torch.zeros_like(predictions[:, 4:, :]).scatter(1, labels, scores)
    return torch.cat((predictions[:, :4, :], selected), dim=1)


class SingleLabelPredictor(YOLOv10DetectionPredictor):
    def postprocess(self, preds, img, orig_imgs):
        raw = preds["one2one"] if isinstance(preds, dict) else preds
        if isinstance(raw, (list, tuple)):
            raw = raw[0]
        if raw.shape[-1] == 6:
            raise ValueError("Predecoded detector output has no proposal/class provenance")
        # Preserve upstream confidence filtering, scaling and Results construction.
        # Resolve class ambiguity before decoding, without spatial suppression.
        return super().postprocess(single_label_proposals(raw), img, orig_imgs)


class SingleLabelYOLOv10(YOLOv10):
    def _load(self, weights, task=None):
        """Local PT adapter: explicitly restrict deserialization without global overrides.

        Compatibility normalization follows doclayout-yolo 0.0.4's
        attempt_load_one_weight; the upstream download/unrestricted loader is bypassed.
        """
        path = Path(weights)
        if path.suffix != ".pt" or not path.is_file():
            raise ValueError("DocLayout requires an existing local .pt checkpoint")
        self.ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = (self.ckpt.get("ema") or self.ckpt["model"]).to("cpu").float()
        args = {**DEFAULT_CFG_DICT, **self.ckpt.get("train_args", {})}
        model.args = {key: value for key, value in args.items() if key in DEFAULT_CFG_KEYS}
        model.pt_path = str(path)
        model.task = guess_model_task(model)
        if not hasattr(model, "stride"):
            model.stride = torch.tensor([32.0])
        self.model = model.eval()
        for module in self.model.modules():
            if hasattr(module, "inplace"):
                module.inplace = True
            elif isinstance(module, torch.nn.Upsample) and not hasattr(
                module, "recompute_scale_factor"
            ):
                module.recompute_scale_factor = None
        self.task = self.model.args["task"]
        self.overrides = self.model.args = self._reset_ckpt_args(self.model.args)
        self.ckpt_path = self.model.pt_path
        self.overrides.update(model=str(path), task=self.task)
        self.model_name = str(path)

    @property
    def task_map(self):
        mapping = super().task_map
        mapping["detect"]["predictor"] = SingleLabelPredictor
        return mapping
