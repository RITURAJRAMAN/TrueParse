"""Backend construction boundary; the application never assembles OCR components itself."""

from ..presets import PRESETS


def build_backend(mode, config, manager, cache):
    if mode == "auto":
        from ..models import ModelManager
        from .automatic import AutomaticBackend

        def load_ocr(ocr_config):
            local = ModelManager(manager.cache_dir, device=manager.device, offline=True)
            backend, _, profiles = build_backend("docling", ocr_config, local, cache)
            return backend, profiles

        backend = AutomaticBackend(config, load_ocr)
        return backend, "native_docling_router", backend.profiles
    if mode == "native":
        from .native import NativeBackend

        return NativeBackend(config), "native", {}
    if cache.mode == mode and all(name in cache.entries for name in PRESETS[mode]):
        profiles = cache.profiles
    else:
        profiles = manager.prepare(mode)
        cache.select(mode)
        cache.profiles = profiles
    if mode == "docling":
        from .docling import DoclingBackend

        return DoclingBackend(config, profiles["docling"], cache), "docling", profiles
    if mode == "paddleocr":
        from .paddle import PaddleBackend

        return (
            PaddleBackend(config, profiles["paddleocr_pipeline"], cache),
            "paddleocr_pipeline",
            profiles,
        )
    if mode == "glmocr":
        from .glm import GLMBackend

        return (
            GLMBackend(config, profiles["glmocr_pipeline"], profiles["docling"], cache),
            "glmocr_pipeline",
            profiles,
        )
    from .visual import VisionBackend

    backend_id = PRESETS[mode][0]
    return (
        VisionBackend(
            config,
            profiles[backend_id],
            runtime_cache=cache,
        ),
        backend_id,
        profiles,
    )
