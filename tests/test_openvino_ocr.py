"""Phase 2 tests for OpenVINO PP-OCRv6 runtime, tier mirrors, and parity."""

# ruff: noqa: E402

from __future__ import annotations

import hashlib
import os
import sys
from difflib import SequenceMatcher
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

from trueparse.backends.onnx_ocr import resolve_ocr_runtime
from trueparse.config import ParseConfig
from trueparse.exceptions import BackendUnavailableError
from trueparse.models import (
    _download_with_mirrors,
    ocr_cpu_assets_for_tier,
)


def test_resolve_ocr_runtime_and_fallback(monkeypatch):
    assert resolve_ocr_runtime("onnxruntime") == "onnxruntime"
    monkeypatch.setattr("trueparse.backends.onnx_ocr.importlib.util.find_spec", lambda name: None)
    assert resolve_ocr_runtime("auto") == "onnxruntime"
    with pytest.raises(BackendUnavailableError, match="openvino"):
        resolve_ocr_runtime("openvino")

    monkeypatch.setattr(
        "trueparse.backends.onnx_ocr.importlib.util.find_spec",
        lambda name: SimpleNamespace(name=name),
    )
    assert resolve_ocr_runtime("auto") == "openvino"
    assert resolve_ocr_runtime("openvino") == "openvino"


def test_mirror_fallback_and_sha256_verification(tmp_path, monkeypatch):
    payload = b"verified-onnx-weights"
    expected_sha = hashlib.sha256(payload).hexdigest()
    attempts = []

    class _FakeResp:
        def __init__(self, body: bytes, fail: bool = False):
            self._body = body
            self._fail = fail

        def raise_for_status(self):
            if self._fail:
                raise OSError("primary mirror timeout")

        def iter_content(self, chunk_size=1024):
            yield self._body

    def fake_get(url, stream=True, timeout=180):
        attempts.append(url)
        if "bad-timeout" in url:
            return _FakeResp(b"", fail=True)
        if "bad-corrupt" in url:
            return _FakeResp(b"corrupted")
        return _FakeResp(payload)

    import requests

    monkeypatch.setattr(requests, "get", fake_get)
    dest = tmp_path / "model.onnx"
    _download_with_mirrors(
        ("https://bad-timeout/m", "https://bad-corrupt/m", "https://good/m"),
        dest,
        expected_sha,
    )
    assert dest.read_bytes() == payload
    assert attempts == ["https://bad-timeout/m", "https://bad-corrupt/m", "https://good/m"]

    with pytest.raises(BackendUnavailableError, match="All mirrors failed"):
        _download_with_mirrors(("https://bad-corrupt/m",), tmp_path / "bad.onnx", expected_sha)
    assert not (tmp_path / "bad.onnx").exists()


def test_ocr_cpu_tier_assets_and_config_defaults():
    for tier in ("tiny", "small", "medium"):
        assets = ocr_cpu_assets_for_tier(tier)
        assert len(assets) == 3
        assert all(isinstance(urls, tuple) and len(urls) == 2 for urls, _, _ in assets)
        assert all(len(digest) == 64 for _, _, digest in assets)
    cfg = ParseConfig()
    assert cfg.ocr_tier == "small"
    assert cfg.ocr_runtime == "auto"
    assert cfg.ocr_precision == "fp32"
    assert cfg.ocr_rectify is True
    assert "torch" not in sys.modules
    assert "paddle" not in sys.modules


def test_openvino_vs_onnxruntime_character_parity():
    pytest.importorskip("openvino")
    cache = Path(os.environ.get("TRUEPARSE_MODEL_CACHE", ".models"))
    model_dir = cache / "ocr-cpu" / "v1" / "rapidocr"
    if not (model_dir / "onnx" / "PP-OCRv6_det_small.onnx").is_file():
        pytest.skip("Local ocr-cpu small cache not present")

    import pypdfium2
    from reportlab.pdfgen.canvas import Canvas

    from trueparse.backends.onnx_ocr import _build_default_rapidocr

    buf = __import__("io").BytesIO()
    c = Canvas(buf, pagesize=(612, 792))
    c.setFont("Helvetica-Bold", 18)
    c.drawString(72, 700, "Quarterly Financial Summary")
    c.setFont("Helvetica", 12)
    c.drawString(72, 660, "Total revenue reached 61,529 USD in Q2 2026.")
    c.drawString(72, 635, "Operating margin improved from 14.2% to 18.4%.")
    c.save()
    doc = pypdfium2.PdfDocument(buf.getvalue())
    bgr = np.asarray(doc[0].render(scale=150 / 72).to_pil().convert("RGB"))[..., ::-1].copy()
    doc.close()

    ort_ocr = _build_default_rapidocr(model_dir, 2, ocr_runtime="onnxruntime")
    ov_ocr = _build_default_rapidocr(model_dir, 2, ocr_runtime="openvino")
    ort_txt = "\n".join(ort_ocr(bgr).txts or [])
    ov_txt = "\n".join(ov_ocr(bgr).txts or [])
    ratio = SequenceMatcher(None, ort_txt, ov_txt).ratio()
    assert ratio >= 0.995, f"parity {ratio:.4f} < 0.995:\nORT={ort_txt!r}\nOV={ov_txt!r}"
    assert "torch" not in sys.modules
    assert "paddle" not in sys.modules
