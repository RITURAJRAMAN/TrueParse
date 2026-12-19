"""Local recognition transport for the official GLM document pipeline.

Implements the SDK's OCR-client contract without opening an HTTP listener or
contacting a service. Layout and result assembly remain upstream responsibilities.
"""

import base64
import hashlib
import io
import threading
import time

from ..exceptions import BackendUnavailableError
from .reading_order import constrain_detector_order


class LocalGLMClient:
    api_host = "in-process"
    api_port = 0

    def __init__(self, root, device="auto", region_timeout=300):
        self.root, self.device, self.region_timeout = root, device, region_timeout
        self.model = self.processor = None
        self.lock = threading.RLock()
        self.calls = []
        self.failures = []
        self.fatal = False

    def start(self):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.device = "cuda" if self.device == "auto" and torch.cuda.is_available() else self.device
        if self.device == "auto":
            self.device = "cpu"
        if self.device == "cuda" and not torch.cuda.is_available():
            raise BackendUnavailableError("CUDA requested but unavailable")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(
            str(self.root), local_files_only=True, trust_remote_code=False
        )
        self.model = (
            AutoModelForImageTextToText.from_pretrained(
                str(self.root),
                local_files_only=True,
                trust_remote_code=False,
                dtype=self.dtype,
                attn_implementation="sdpa",
            )
            .to(self.device)
            .eval()
        )

    def is_alive(self, timeout=5.0):
        return self.model is not None and not self.fatal

    def stop(self):
        import gc

        import torch

        with self.lock:
            self.model = self.processor = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def process(self, request):
        import torch
        from PIL import Image

        with self.lock:
            started = time.monotonic()
            try:
                images, prompts = [], []
                for message in request.get("messages", []):
                    for item in message.get("content", []):
                        if item.get("type") == "text":
                            prompts.append(item["text"])
                        elif item.get("type") == "image_url":
                            uri = item["image_url"]["url"]
                            if not uri.startswith("data:image/") or ";base64," not in uri:
                                raise ValueError("Local GLM accepts embedded images only")
                            images.append(base64.b64decode(uri.split(",", 1)[1], validate=True))
                if len(images) != 1:
                    raise ValueError("Expected one recognition image")
                with Image.open(io.BytesIO(images[0])) as source:
                    image = source.convert("RGB")
                try:
                    messages = [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": image},
                                {"type": "text", "text": "\n".join(prompts)},
                            ],
                        }
                    ]
                    inputs = self.processor.apply_chat_template(
                        messages,
                        tokenize=True,
                        add_generation_prompt=True,
                        return_dict=True,
                        return_tensors="pt",
                    )
                    inputs = {
                        key: value.to(
                            self.device,
                            dtype=self.dtype if value.is_floating_point() else value.dtype,
                        )
                        if isinstance(value, torch.Tensor)
                        else value
                        for key, value in inputs.items()
                    }
                    budget = min(int(request.get("max_tokens", 8192)), 16384)
                    if budget < 1:
                        raise ValueError("Invalid generation budget")
                    with torch.inference_mode():
                        generated = self.model.generate(
                            **inputs,
                            do_sample=False,
                            max_new_tokens=budget,
                            max_time=self.region_timeout,
                            repetition_penalty=float(request.get("repetition_penalty", 1.1)),
                        )
                    tokens = generated[0][inputs["input_ids"].shape[-1] :]
                    content = self.processor.decode(tokens, skip_special_tokens=True)
                    elapsed = time.monotonic() - started
                    truncated = len(tokens) >= budget or elapsed >= self.region_timeout
                    record = {
                        "image_sha256": hashlib.sha256(images[0]).hexdigest(),
                        "prompt": "\n".join(prompts),
                        "tokens": len(tokens),
                        "seconds": elapsed,
                        "truncated": truncated,
                    }
                    self.calls.append(record)
                    if truncated:
                        self.failures.append({**record, "error": "Recognition budget exhausted"})
                    return {
                        "choices": [
                            {
                                "message": {"content": content},
                                "finish_reason": "length" if truncated else "stop",
                            }
                        ],
                        "usage": {"completion_tokens": len(tokens)},
                    }, 200
                finally:
                    image.close()
            except Exception as error:
                self.failures.append(
                    {
                        "error": "Local recognition failed.",
                        "type": type(error).__name__,
                        "seconds": time.monotonic() - started,
                    }
                )
                if isinstance(error, torch.OutOfMemoryError):
                    self.fatal = True
                raise


class OrderedGLMLayout:
    def __init__(self, detector):
        self.detector = detector

    def __getattr__(self, name):
        return getattr(self.detector, name)

    def process(self, *args, **kwargs):
        pages, images = self.detector.process(*args, **kwargs)
        output = []
        for regions in pages:
            boxes = [
                {
                    "label": region["label"],
                    "coordinate": region["bbox_2d"],
                    "order": region["index"],
                    "region": region,
                }
                for region in regions
            ]
            ordered = constrain_detector_order(boxes)
            output.append(
                [
                    {**box["region"], "index": index, "predicted_index": box["region"]["index"]}
                    for index, box in enumerate(ordered)
                ]
            )
        return output, images
