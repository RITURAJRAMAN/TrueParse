"""Trace actual YOLO proposal identity through class-pair decoding."""

import json
from pathlib import Path


def main():
    from doclayout_yolo.models.yolov10.predict import YOLOv10DetectionPredictor
    from verification_support import recognition_image

    from trueparse.backends.inference import DocLayoutDetector
    from trueparse.models import ModelManager

    profile = ModelManager(".models", offline=True)._prepare_model("doclayout-yolo")
    profile.inventory().verify(profile.root)
    evidence = {}

    class Probe(YOLOv10DetectionPredictor):
        def postprocess(self, preds, img, orig_imgs):
            raw = preds["one2one"] if isinstance(preds, dict) else preds
            if isinstance(raw, (tuple, list)):
                raw = raw[0]
            evidence["raw_shape"] = list(raw.shape)
            proposals = raw.transpose(-1, -2)
            scores = proposals[..., 4:]
            candidate_ids = scores.amax(-1).topk(self.args.max_det, dim=-1).indices
            shortlisted = scores.gather(
                1, candidate_ids.unsqueeze(-1).expand(-1, -1, scores.shape[-1])
            )
            values, pairs = shortlisted.flatten(1).topk(self.args.max_det, dim=-1)
            ids = candidate_ids.gather(1, pairs // scores.shape[-1])
            labels = pairs % scores.shape[-1]
            evidence["decoded_pairs"] = [
                {"proposal": int(i), "label": self.model.names[int(label)], "score": float(score)}
                for i, label, score in zip(ids[0], labels[0], values[0])
                if score > self.args.conf
            ]
            evidence["agnostic_nms_requested"] = self.args.agnostic_nms
            return super().postprocess(preds, img, orig_imgs)

    detector = DocLayoutDetector(profile)
    try:
        with recognition_image() as image:
            probe = Probe(
                overrides={
                    **detector.model.overrides,
                    "mode": "predict",
                    "imgsz": 1024,
                    "conf": 0.25,
                    "device": detector.device,
                    "verbose": False,
                    "agnostic_nms": True,
                    "save": False,
                }
            )
            results = detector.model.predict(
                image,
                predictor=probe,
                imgsz=1024,
                conf=0.25,
                device=detector.device,
                verbose=False,
                agnostic_nms=True,
            )[0]
            evidence["upstream_result_count"] = len(results.boxes)
            evidence["boxes"] = results.boxes.xyxy.cpu().tolist()
            detector.model.predictor = None
            evidence["corrected_regions"] = detector.detect(image)
            assert len(evidence["corrected_regions"]) == 2
            assert len(evidence["decoded_pairs"]) == 3
    finally:
        detector.close()
    destination = Path("output/model-validation/layout-decoding-trace.json")
    destination.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
