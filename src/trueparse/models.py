"""Automatic, locked and resumable preparation of explicitly selected presets."""

import importlib.util
import logging
import os
import shutil
from fnmatch import fnmatch
from pathlib import Path

from .backends.artifacts import ModelManifest
from .backends.runtime import ModelProfile
from .exceptions import BackendUnavailableError
from .hashing import sha256_file
from .presets import MODELS, PRESETS, validate_mode

LOGGER = logging.getLogger(__name__)
PATTERNS = (
    "*.json",
    "*.safetensors",
    "*.onnx",
    "*.model",
    "*.pt",
    "*.txt",
    "*.jinja",
    "*.yml",
    "*.yaml",
    "LICENSE*",
    "README.md",
)

OCR_CPU_BUNDLE_VERSION = "v1"
OCR_CPU_MODEL_ID = "trueparse/ocr-cpu-ppocrv6-slanetplus"
_SLANET_ASSET = (
    (
        "https://huggingface.co/opticsWolf/slanet-plus-onnx/resolve/40bbe318364ce6e3d24301745936d98b388a7524/slanet-plus.onnx",
        "https://www.modelscope.cn/models/RapidAI/RapidTable/resolve/v2.0.0/slanet-plus.onnx",
    ),
    "table/slanet-plus.onnx",
    "d57a942af6a2f57d6a4a0372573c696a2379bf5857c45e2ac69993f3b334514b",
)
OCR_CPU_TIER_ASSETS = {
    "tiny": (
        (
            "https://huggingface.co/m92/rapidocr-pp-ocrv6-tiny-onnx/resolve/b902baea5778ddf7e79d1dce549d3c7e521e9f31/PP-OCRv6_det_tiny.onnx",
            "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/det/PP-OCRv6_det_tiny.onnx",
        ),
        "rapidocr/onnx/PP-OCRv6_det_tiny.onnx",
        "f42c0fbd294d95eac1a550e131b277dac97462c8025fa4b6c3cec1b7894bd3d5",
    ),
    "small": (
        (
            "https://huggingface.co/m92/rapidocr-pp-ocrv6-small-onnx/resolve/066b7a1ad9f3606e0ade1fbd24d06f0e0e24c122/PP-OCRv6_det_small.onnx",
            "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/det/PP-OCRv6_det_small.onnx",
        ),
        "rapidocr/onnx/PP-OCRv6_det_small.onnx",
        "090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f",
    ),
    "medium": (
        (
            "https://huggingface.co/m92/rapidocr-pp-ocrv6-medium-onnx/resolve/43746df618bb725fc15de2f9d680dafec49d71c6/PP-OCRv6_det_medium.onnx",
            "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/det/PP-OCRv6_det_medium.onnx",
        ),
        "rapidocr/onnx/PP-OCRv6_det_medium.onnx",
        "92078b7355007ccfffcd4c8cd441a3afd4538904d06881b29a155e1e679907c2",
    ),
}
OCR_CPU_TIER_REC_ASSETS = {
    "tiny": (
        (
            "https://huggingface.co/m92/rapidocr-pp-ocrv6-tiny-onnx/resolve/b902baea5778ddf7e79d1dce549d3c7e521e9f31/PP-OCRv6_rec_tiny.onnx",
            "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/rec/PP-OCRv6_rec_tiny.onnx",
        ),
        "rapidocr/onnx/PP-OCRv6_rec_tiny.onnx",
        "e16e242de5937ad92609223f19bc2aff3727ee40b095f996907c24749bad251b",
    ),
    "small": (
        (
            "https://huggingface.co/m92/rapidocr-pp-ocrv6-small-onnx/resolve/066b7a1ad9f3606e0ade1fbd24d06f0e0e24c122/PP-OCRv6_rec_small.onnx",
            "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/rec/PP-OCRv6_rec_small.onnx",
        ),
        "rapidocr/onnx/PP-OCRv6_rec_small.onnx",
        "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884",
    ),
    "medium": (
        (
            "https://huggingface.co/m92/rapidocr-pp-ocrv6-medium-onnx/resolve/43746df618bb725fc15de2f9d680dafec49d71c6/PP-OCRv6_rec_medium.onnx",
            "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/rec/PP-OCRv6_rec_medium.onnx",
        ),
        "rapidocr/onnx/PP-OCRv6_rec_medium.onnx",
        "eef444829dbbe18d7fea59a3f6eb75647518d2b3a9568d27c92e42940204894b",
    ),
}


def ocr_cpu_assets_for_tier(tier: str = "small"):
    if tier not in OCR_CPU_TIER_ASSETS:
        raise ValueError(f"Unsupported ocr_tier: {tier!r}; expected tiny, small, or medium")
    return (OCR_CPU_TIER_ASSETS[tier], OCR_CPU_TIER_REC_ASSETS[tier], _SLANET_ASSET)


OCR_CPU_ASSETS = ocr_cpu_assets_for_tier("small")
OCR_CPU_PINNED_WEIGHTS = {rel: digest for _, rel, digest in OCR_CPU_ASSETS}


def _download_with_mirrors(urls: tuple[str, ...], dest: Path, expected_sha: str) -> None:
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for url in urls:
        try:
            response = requests.get(url, stream=True, timeout=180)
            response.raise_for_status()
            with dest.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)
            actual = sha256_file(dest)
            if actual != expected_sha:
                dest.unlink(missing_ok=True)
                raise BackendUnavailableError(
                    f"Checksum mismatch for {dest.name} from {url}: {actual} != {expected_sha}"
                )
            return
        except Exception as error:
            last_error = error
            dest.unlink(missing_ok=True)
            LOGGER.warning("Mirror download failed for %s (%s): %s", dest.name, url, error)
    raise BackendUnavailableError(
        f"All mirrors failed for {dest.name}: {last_error}"
    ) from last_error


def _resolve_ocr_engine(device: str, ocr_engine: str) -> str:
    if ocr_engine == "onnx":
        return "onnx"
    if ocr_engine == "vlm":
        return "vlm"
    if device == "cpu":
        return "onnx"
    if device == "cuda":
        return "vlm"
    # Auto-select vlm only when vLLM is available (Linux/WSL2/Docker CUDA);
    # native Windows transformers fallback is slower than pure ONNX CPU.
    if (
        importlib.util.find_spec("vllm") is not None
        and importlib.util.find_spec("torch") is not None
    ):
        import torch

        if torch.cuda.is_available():
            return "vlm"
    return "onnx"


def _prepare_ocr_cpu_bundle(
    cache_root: Path, *, device: str, offline: bool, ocr_tier: str = "small"
):
    from .backends.bundles import prepare_pipeline_bundle

    assets = ocr_cpu_assets_for_tier(ocr_tier)
    pinned = {rel: digest for _, rel, digest in assets}
    bundle_name = "ocr-cpu" if ocr_tier == "small" else f"ocr-cpu-{ocr_tier}"
    model_id = (
        OCR_CPU_MODEL_ID
        if ocr_tier == "small"
        else f"trueparse/ocr-cpu-ppocrv6-{ocr_tier}-slanetplus"
    )

    def download(staging: Path) -> None:
        for urls, rel, expected in assets:
            dest = staging / rel
            if dest.is_file() and sha256_file(dest) == expected:
                continue
            _download_with_mirrors(urls, dest, expected)

    return prepare_pipeline_bundle(
        cache_root,
        name=bundle_name,
        bundle_version=OCR_CPU_BUNDLE_VERSION,
        model_id=model_id,
        license_text="Apache-2.0",
        device=device,
        offline=offline,
        download=download,
        pinned_files=pinned,
    )


def default_cache():
    from platformdirs import user_cache_path

    return Path(os.environ.get("TRUEPARSE_MODEL_CACHE", user_cache_path("trueparse")))


class ModelManager:
    def __init__(self, cache_dir=None, *, device="auto", offline=False):
        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be auto, cpu, or cuda")
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.device, self.offline = device, offline
        self._prepared = {}

    def prepare(self, mode, *, ocr_engine="auto", ocr_tier="small"):
        validate_mode(mode)
        if mode == "native":
            return {}
        root = self.cache_dir if self.cache_dir is not None else default_cache()
        selected_engine = _resolve_ocr_engine(self.device, ocr_engine)
        if selected_engine == "vlm":
            layout_profile = self._prepare_model("pp-doclayout-v4-onnx")
            rec_profile = self._prepare_model("paddleocr-vl-1.8")
            return {
                "pp-doclayout-v4-onnx": layout_profile,
                "paddleocr-vl-1.8": rec_profile,
            }
        layout_profile = self._prepare_model("pp-doclayout-v4-int8-onnx")
        cpu_profile = _prepare_ocr_cpu_bundle(
            root, device="cpu", offline=self.offline, ocr_tier=ocr_tier
        )
        return {
            "pp-doclayout-v4-int8-onnx": layout_profile,
            "ocr-cpu": cpu_profile,
        }

    def _prepare_model(self, name):
        from filelock import FileLock, Timeout

        definition = MODELS[name]
        root = (self.cache_dir if self.cache_dir is not None else default_cache()).resolve()
        parent = root / name
        target = parent / definition.revision
        try:
            if name in self._prepared:
                profile = self._verify(name, self._prepared[name].root)
                self._prepared[name] = profile
                return profile
            # Verify existing bundles without creating a writable lock directory,
            # so preloaded read-only containers work offline too.
            if not target.exists() and (parent / "manifest.json").is_file():
                target = parent
            if (target / "manifest.json").is_file():
                profile = self._verify(name, target)
                self._prepared[name] = profile
                return profile
            if self.offline:
                raise BackendUnavailableError(
                    f"{name} is not cached; offline mode forbids downloading"
                )
            parent.mkdir(parents=True, exist_ok=True)
            with FileLock(str(parent / "prepare.lock"), timeout=1800):
                # Reuse the earlier development provisioner's verified flat cache.
                if not target.exists() and (parent / "manifest.json").is_file():
                    target = parent
                if not (target / "manifest.json").is_file():
                    if self.offline:
                        raise BackendUnavailableError(
                            f"{name} is not cached; offline mode forbids downloading"
                        )
                    if target.exists():
                        raise BackendUnavailableError(
                            f"Incomplete model cache at {target}; move it aside and retry"
                        )
                    staging = parent / f".partial-{definition.revision}"
                    staging.mkdir(exist_ok=True)
                    self._download(name, staging)
                    profile = self._verify(name, staging)
                    os.replace(staging, target)
                    profile = profile.model_copy(update={"root": target})
                else:
                    profile = self._verify(name, target)
                self._prepared[name] = profile
                return profile
        except Timeout as error:
            raise BackendUnavailableError(f"Timed out waiting for {name} preparation") from error
        except BackendUnavailableError:
            raise
        except Exception as error:
            raise BackendUnavailableError(f"Could not prepare {name}: {error}") from error

    def _verify(self, name, root):
        definition = MODELS[name]
        profile = ModelProfile(root=root, device=self.device, checkpoint=definition.checkpoint)
        manifest = profile.inventory()
        if manifest.revision != definition.revision or manifest.model_id != definition.repository:
            raise BackendUnavailableError(f"Cached identity does not match pinned model {name}")
        manifest.verify(root)
        return profile.bind_inventory(manifest)

    def _download(self, name, staging):
        from huggingface_hub import HfApi, snapshot_download

        definition = MODELS[name]
        LOGGER.warning("Preparing %s; downloading pinned weights to %s", name, staging)
        info = HfApi().model_info(
            definition.repository, revision=definition.revision, files_metadata=True
        )
        expected = [
            f for f in info.siblings if any(fnmatch(f.rfilename, pattern) for pattern in PATTERNS)
        ]
        size = sum(f.size or 0 for f in expected)
        if shutil.disk_usage(staging).free < size + 256 * 1024 * 1024:
            raise BackendUnavailableError(f"Insufficient disk space to prepare {name}")
        snapshot_download(
            definition.repository,
            revision=definition.revision,
            local_dir=staging,
            allow_patterns=list(PATTERNS),
        )
        files = []
        for remote in expected:
            path = (staging / remote.rfilename).resolve()
            if not path.is_relative_to(staging.resolve()) or not path.is_file():
                raise BackendUnavailableError(
                    "Downloaded artifact missing or outside model directory"
                )
            digest = sha256_file(path)
            if remote.lfs and digest != remote.lfs.sha256:
                raise BackendUnavailableError(
                    f"Downloaded artifact checksum mismatch: {remote.rfilename}"
                )
            files.append({"path": remote.rfilename, "sha256": digest})
        manifest = ModelManifest(
            model_id=definition.repository,
            revision=definition.revision,
            license=definition.license,
            files=files,
        )
        (staging / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        LOGGER.warning("%s is ready for offline use", name)


class RuntimeCache:
    """One active preset per parser: at most one recognizer and one detector."""

    def __init__(self):
        self.mode = None
        self.entries = {}
        self.profiles = {}

    def select(self, mode):
        if mode != self.mode:
            self.close()
            self.mode = mode

    def acquire(self, name, factory):
        if name not in self.entries:
            self.entries[name] = factory()
        return self.entries[name]

    def close(self):
        entries, self.entries = self.entries, {}
        self.mode = None
        self.profiles = {}
        failure = None
        for value in entries.values():
            try:
                value.close()
            except Exception as error:
                failure = error
        if failure:
            raise failure


def main():
    """Optional prefetch entry point for image builds and offline deployments."""
    import argparse

    parser = argparse.ArgumentParser(description="Prepare selected TrueParse model presets")
    parser.add_argument("modes", nargs="+", choices=list(PRESETS))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--tier", choices=["tiny", "small", "medium"], default="small")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    manager = ModelManager(args.cache_dir, device=args.device, offline=args.offline)
    try:
        for mode in args.modes:
            manager.prepare(mode, ocr_tier=args.tier)
            print(f"{mode}: ready")
    except BackendUnavailableError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
