"""Backend construction boundary; the application never assembles OCR components itself."""


def build_backend(mode, config, manager, cache):
    if mode == "native":
        from .native import NativeBackend

        return NativeBackend(config), "native", {}
    if mode == "ocr":
        from ..models import _resolve_ocr_engine
        from .ocr_router import OCRRouterBackend

        selected_engine = _resolve_ocr_engine(manager.device, config.ocr_engine)

        def load_recognizer(ocr_config):
            if selected_engine == "vlm":
                cache_key = "ocr:vlm"
                resolved_runtime = "vllm"
            else:
                from .onnx_ocr import resolve_ocr_runtime

                resolved_runtime = resolve_ocr_runtime(ocr_config.ocr_runtime)
                cache_key = (
                    f"ocr:onnx:{ocr_config.ocr_tier}:{resolved_runtime}:{ocr_config.ocr_precision}"
                )
            if cache.mode == cache_key and cache_key in cache.entries:
                engine = cache.entries[cache_key]
                if hasattr(engine, "enable_tables"):
                    engine.enable_tables = ocr_config.tables != "off"
                if hasattr(engine, "ocr_rectify"):
                    engine.ocr_rectify = ocr_config.ocr_rectify
                return engine, getattr(engine, "engine_name", cache_key), cache.profiles
            profiles = manager.prepare(
                "ocr", ocr_engine=selected_engine, ocr_tier=ocr_config.ocr_tier
            )
            cache.select(cache_key)
            cache.profiles = profiles
            if selected_engine == "vlm":
                from .vlm_ocr import VlmOCREngine

                engine = cache.acquire(
                    cache_key,
                    lambda: VlmOCREngine(
                        layout_model_dir=profiles["pp-doclayout-v4-onnx"].root,
                        model_dir=profiles["paddleocr-vl-1.8"].root,
                        device="cuda" if manager.device == "auto" else manager.device,
                        ocr_rectify=ocr_config.ocr_rectify,
                    ),
                )
                engine.ocr_rectify = ocr_config.ocr_rectify
            else:
                from .onnx_ocr import ENGINE_NAME, OnnxOCREngine

                cpu_root = profiles["ocr-cpu"].root
                engine = cache.acquire(
                    cache_key,
                    lambda: OnnxOCREngine(
                        layout_model_dir=profiles["pp-doclayout-v4-int8-onnx"].root,
                        ocr_model_dir=cpu_root / "rapidocr",
                        table_model_dir=cpu_root / "table",
                        ocr_workers=ocr_config.ocr_workers,
                        enable_tables=ocr_config.tables != "off",
                        ocr_rectify=ocr_config.ocr_rectify,
                        ocr_tier=ocr_config.ocr_tier,
                        ocr_runtime=resolved_runtime,
                        ocr_precision=ocr_config.ocr_precision,
                    ),
                )
                engine.enable_tables = ocr_config.tables != "off"
                engine.ocr_rectify = ocr_config.ocr_rectify
                engine.engine_name = ENGINE_NAME
            return engine, getattr(engine, "engine_name", cache_key), profiles

        backend = OCRRouterBackend(config, load_recognizer)
        return backend, f"ocr_router_{selected_engine}", backend.profiles
    raise ValueError(f"Unsupported mode: {mode}")
