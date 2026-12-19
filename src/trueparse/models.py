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
    "*.model",
    "*.pt",
    "*.txt",
    "*.jinja",
    "LICENSE*",
    "README.md",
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

    def prepare(self, mode):
        validate_mode(mode)
        if mode == "auto":
            raise ValueError("Prepare docling to provide local OCR for automatic mode.")
        if mode == "native":
            return {}
        if mode == "glmocr":
            from .backends.docling import prepare_bundle as prepare_fallback
            from .backends.glm import prepare_bundle

            root = self.cache_dir if self.cache_dir is not None else default_cache()
            try:
                return {
                    "glmocr_pipeline": prepare_bundle(
                        root, device=self.device, offline=self.offline
                    ),
                    "docling": prepare_fallback(root, device="cpu", offline=self.offline),
                }
            except BackendUnavailableError:
                raise
            except Exception as error:
                raise BackendUnavailableError(
                    f"Could not prepare GLM pipeline assets: {error}"
                ) from error
        if mode == "paddleocr":
            from .backends.paddle import prepare_bundle

            try:
                return {
                    "paddleocr_pipeline": prepare_bundle(
                        self.cache_dir if self.cache_dir is not None else default_cache(),
                        device=self.device,
                        offline=self.offline,
                    )
                }
            except BackendUnavailableError:
                raise
            except Exception as error:
                raise BackendUnavailableError(
                    f"Could not prepare Paddle pipeline assets: {error}"
                ) from error
        if mode == "docling":
            from .backends.docling import prepare_bundle

            try:
                return {
                    "docling": prepare_bundle(
                        self.cache_dir if self.cache_dir is not None else default_cache(),
                        device=self.device,
                        offline=self.offline,
                    )
                }
            except BackendUnavailableError:
                raise
            except Exception as error:
                raise BackendUnavailableError(
                    f"Could not prepare Docling assets: {error}"
                ) from error
        required = ["torch", "doclayout_yolo", "huggingface_hub"]
        missing = [name for name in required if importlib.util.find_spec(name) is None]
        if missing:
            raise BackendUnavailableError(
                f"Install the selected preset first: pip install 'trueparse[{mode}]'. Missing: {', '.join(missing)}"
            )
        return {name: self._prepare_model(name) for name in PRESETS[mode]}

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
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    manager = ModelManager(args.cache_dir, offline=args.offline)
    try:
        for mode in args.modes:
            manager.prepare(mode)
            print(f"{mode}: ready")
    except BackendUnavailableError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
