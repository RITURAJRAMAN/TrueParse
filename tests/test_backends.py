"""Preset selection, native isolation, and model integrity contracts."""

import hashlib
import json

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from trueparse import ParseConfig, Parser
from trueparse.backends.artifacts import ModelFile, ModelManifest
from trueparse.exceptions import BackendUnavailableError, InputError, PartialResultError
from trueparse.server import create_app


def model_manifest(tmp_path):
    (tmp_path / "weights.bin").write_bytes(b"synthetic-test-artifact")
    return ModelManifest(
        model_id="test/model",
        revision="a" * 40,
        license="test-only",
        files=(
            ModelFile(
                path="weights.bin", sha256=hashlib.sha256(b"synthetic-test-artifact").hexdigest()
            ),
        ),
    )


@pytest.mark.parametrize(
    "path", ["../weights", "..\\weights", "/weights", "C:\\weights", "https://host/file"]
)
def test_model_files_cannot_escape_or_download(path):
    with pytest.raises(ValidationError):
        ModelFile(path=path, sha256="a" * 64)


def test_missing_tampered_and_unpinned_artifacts_are_rejected(tmp_path):
    manifest = model_manifest(tmp_path)
    manifest.verify(tmp_path)
    with pytest.raises(ValidationError):
        ModelManifest(model_id="test", revision="main", license="test", files=manifest.files)
    (tmp_path / "weights.bin").write_bytes(b"tampered")
    with pytest.raises(BackendUnavailableError, match="checksum"):
        manifest.verify(tmp_path)
    (tmp_path / "weights.bin").unlink()
    with pytest.raises(BackendUnavailableError):
        manifest.verify(tmp_path)


def test_stale_constructor_options_rejected():
    with pytest.raises(ValidationError):
        ParseConfig(backend="glm-ocr")
    with pytest.raises(ValidationError):
        ParseConfig(model_policy="allow_vision")
    with pytest.raises(TypeError):
        Parser(mode="glmocr")


def test_native_never_prepares_models_and_close_is_explicit(monkeypatch, pdf_bytes):
    def forbidden(*args):
        raise AssertionError("Native parsing must not prepare models")

    parser = Parser()
    monkeypatch.setattr(parser._manager, "prepare", forbidden)
    result = parser.parse(pdf_bytes)
    assert result.document.manifest["mode"] == "native"
    with pytest.raises(InputError):
        parser.parse(pdf_bytes, mode="unknown")
    parser.close()
    parser.close()
    with pytest.raises(RuntimeError, match="closed"):
        parser.parse(pdf_bytes)


def test_mode_does_not_persist_between_calls_and_runtime_is_reused(
    monkeypatch, tmp_path, pdf_bytes
):
    from trueparse.backends.native import NativeBackend

    manifest = model_manifest(tmp_path)

    class Profile:
        root = tmp_path

        def inventory(self):
            return manifest

    loaded, closed = [], []

    class Resource:
        engine_name = "fake_ocr"

        def __init__(self):
            loaded.append(True)

        def parse_pages(self, pages):
            return []

        def close(self):
            closed.append(True)

    import sys
    import types

    from trueparse.backends.recognizer import PageImage

    fake_onnx_ocr = types.ModuleType("trueparse.backends.onnx_ocr")
    fake_onnx_ocr.ENGINE_NAME = "fake_ocr"
    fake_onnx_ocr.resolve_ocr_runtime = lambda runtime="auto": "onnxruntime"
    fake_onnx_ocr.OnnxOCREngine = lambda **kwargs: Resource()
    monkeypatch.setitem(sys.modules, "trueparse.backends.onnx_ocr", fake_onnx_ocr)
    monkeypatch.setattr(
        "trueparse.backends.ocr_router.render_page_images",
        lambda content, pages, **kwargs: [
            PageImage(page.index + 1, page.index, page.width, page.height, page.rotation, 1.0, None)
            for page in pages
        ],
    )
    with Parser(device="cpu") as parser:
        monkeypatch.setattr(
            parser._manager,
            "prepare",
            lambda mode, **kwargs: {
                "pp-doclayout-v4-int8-onnx": Profile(),
                "ocr-cpu": Profile(),
            },
        )
        assert parser.parse(pdf_bytes, mode="ocr").document.manifest["mode"] == "ocr"
        assert parser.parse(pdf_bytes).document.manifest["mode"] == "native"
        # Trigger recognizer load with force_ocr on a born-digital PDF.
        ocr_config = ParseConfig(force_ocr=True, ocr_engine="onnx")
        parser._parse_job(pdf_bytes, ocr_config, "ocr")
        parser._parse_job(pdf_bytes, ocr_config, "ocr")
        assert loaded == [True]
        assert NativeBackend is not None
    assert closed == [True]


def test_facade_strict_partial_results(monkeypatch, pdf_bytes):
    from trueparse.backends.native import NativeBackend

    original = NativeBackend.parse

    def partial(self, source, **kwargs):
        result = original(self, source, **kwargs)
        result.document.status = "partial"
        return result

    monkeypatch.setattr(NativeBackend, "parse", partial)
    with Parser(ParseConfig(errors="strict")) as parser:
        with pytest.raises(PartialResultError) as failure:
            parser.parse(pdf_bytes)
    assert failure.value.result.document.manifest["mode"] == "native"


def test_http_cannot_enable_models_or_use_stale_options(tmp_path, pdf_bytes):
    app = create_app(tmp_path, start_worker=False)
    with TestClient(app) as client:
        capabilities = client.get("/v1/capabilities").json()
        assert capabilities["enabled_modes"] == ["native"]
        for mode in ("ocr", "glmocr", "paddleocr", "zeroocr", "unknown"):
            response = client.post(
                "/v1/jobs", files={"file": ("sample.pdf", pdf_bytes)}, data={"mode": mode}
            )
            assert response.status_code == 422
        response = client.post(
            "/v1/jobs",
            files={"file": ("sample.pdf", pdf_bytes)},
            data={"options": json.dumps({"backend": "glm-ocr"})},
        )
        assert response.status_code == 422
        with app.state.store.connect() as db:
            assert db.execute("SELECT count(*) FROM jobs").fetchone()[0] == 0


def test_server_prepares_enabled_presets_but_defaults_requests_to_native(
    tmp_path, pdf_bytes, monkeypatch
):
    prepared = []
    monkeypatch.setattr(
        "trueparse.server.ModelManager.prepare", lambda self, mode: prepared.append(mode)
    )
    app = create_app(tmp_path, start_worker=False, enabled_modes=["ocr"])
    with TestClient(app) as client:
        assert prepared == ["native", "ocr"]
        native = client.post("/v1/jobs", files={"file": ("test.pdf", pdf_bytes)})
        assert native.status_code == 202
        assert native.json()["mode"] == "native"
        assisted = client.post(
            "/v1/jobs", files={"file": ("test.pdf", pdf_bytes)}, data={"mode": "ocr"}
        )
        assert assisted.status_code == 202
        assert assisted.json()["mode"] == "ocr"


def test_server_startup_failure_is_not_reported_ready(tmp_path, monkeypatch):
    def failed(self, mode):
        if mode != "native":
            raise BackendUnavailableError("offline cache missing")

    monkeypatch.setattr("trueparse.server.ModelManager.prepare", failed)
    app = create_app(tmp_path, enabled_modes=["ocr"])
    with pytest.raises(BackendUnavailableError, match="offline"):
        with TestClient(app):
            pass
    assert app.state.worker.thread is None


def test_shared_parser_serializes_backend_calls(monkeypatch, pdf_bytes):
    import time
    from concurrent.futures import ThreadPoolExecutor

    from trueparse.backends.native import NativeBackend

    original = NativeBackend.parse
    active, peak = 0, 0

    def observed(self, source, **kwargs):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        try:
            time.sleep(0.02)
            return original(self, source, **kwargs)
        finally:
            active -= 1

    monkeypatch.setattr(NativeBackend, "parse", observed)
    with Parser() as parser, ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(parser.parse, [pdf_bytes] * 4))
    assert len(results) == 4
    assert peak == 1


def test_worker_configuration_does_not_change_parser_defaults(pdf_bytes):
    with Parser() as parser:
        original = parser.config
        job = parser._parse_job(pdf_bytes, ParseConfig(tables="off"), "native")
        assert json.loads(job.document.manifest["config"])["tables"] == "off"
        assert parser.config is original
        result = parser.parse(pdf_bytes)
        assert json.loads(result.document.manifest["config"])["tables"] == "ruled"
