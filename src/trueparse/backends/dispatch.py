"""Backend construction boundary; the application never assembles OCR components itself."""


def build_backend(mode, config, manager, cache):
    if mode == "native":
        from .native import NativeBackend

        return NativeBackend(config), "native", {}
    if mode == "ocr":
        from ..models import _resolve_ocr_engine
        from .ocr_router import OCRRouterBackend

        selected_engine = _resolve_ocr_engine(manager.device, config.ocr_engine)
        cache_key = f"ocr:{selected_engine}"

        def load_recognizer(ocr_config):
            if cache.mode == cache_key and cache_key in cache.entries:
                engine = cache.entries[cache_key]
                if hasattr(engine, "enable_tables"):
                    engine.enable_tables = ocr_config.tables != "off"
                return engine, getattr(engine, "engine_name", cache_key), cache.profiles
            profiles = manager.prepare("ocr", ocr_engine=selected_engine)
            cache.select(cache_key)
            cache.profiles = profiles
            if selected_engine == "vlm":
                from .vlm_ocr import VlmOCREngine

                engine = cache.acquire(
                    cache_key,
                    lambda: VlmOCREngine(
                        layout_model_dir=profiles["pp-doclayout-v3-onnx"].root,
                        orientation_model_dir=profiles["pp-lcnet-doc-ori-onnx"].root,
                        model_dir=profiles["paddleocr-vl-1.6"].root,
                        device="cuda" if manager.device == "auto" else manager.device,
                    ),
                )
            else:
                from .onnx_ocr import ENGINE_NAME, OnnxOCREngine

                cpu_root = profiles["ocr-cpu"].root
                engine = cache.acquire(
                    cache_key,
                    lambda: OnnxOCREngine(
                        layout_model_dir=profiles["pp-doclayout-v3-onnx"].root,
                        orientation_model_dir=profiles["pp-lcnet-doc-ori-onnx"].root,
                        ocr_model_dir=cpu_root / "rapidocr",
                        table_model_dir=cpu_root / "table",
                        ocr_workers=ocr_config.ocr_workers,
                        enable_tables=ocr_config.tables != "off",
                    ),
                )
                engine.enable_tables = ocr_config.tables != "off"
                engine.engine_name = ENGINE_NAME
            return engine, getattr(engine, "engine_name", cache_key), profiles

        backend = OCRRouterBackend(config, load_recognizer)
        return backend, f"ocr_router_{selected_engine}", backend.profiles
    raise ValueError(f"Unsupported mode: {mode}")
