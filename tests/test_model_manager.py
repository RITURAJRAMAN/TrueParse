import hashlib
from concurrent.futures import ThreadPoolExecutor

import pytest

from trueparse.backends.artifacts import ModelManifest
from trueparse.exceptions import BackendUnavailableError
from trueparse.models import ModelManager, RuntimeCache
from trueparse.presets import MODELS


def write_fixture(name, folder):
    definition = MODELS[name]
    (folder / "weights.bin").write_bytes(b"model fixture")
    manifest = ModelManifest(
        model_id=definition.repository,
        revision=definition.revision,
        license="test",
        files=[{"path": "weights.bin", "sha256": hashlib.sha256(b"model fixture").hexdigest()}],
    )
    (folder / "manifest.json").write_text(manifest.model_dump_json(), encoding="utf-8")


def test_native_does_not_check_dependencies_or_create_cache(tmp_path, monkeypatch):
    def forbidden(*args):
        raise AssertionError("Native must not inspect model dependencies")

    monkeypatch.setattr("trueparse.models.importlib.util.find_spec", forbidden)
    assert ModelManager(tmp_path / "cache").prepare("native") == {}
    assert not (tmp_path / "cache").exists()


def test_selected_preset_only_and_offline_reuse(tmp_path, monkeypatch):
    monkeypatch.setattr("trueparse.models.importlib.util.find_spec", lambda name: True)
    calls = []

    def download(self, name, staging):
        calls.append(name)
        write_fixture(name, staging)

    monkeypatch.setattr(ModelManager, "_download", download)
    assert set(ModelManager(tmp_path).prepare("zeroocr")) == {"doclayout-yolo"}
    assert calls == ["doclayout-yolo"]
    ModelManager(tmp_path, offline=True).prepare("zeroocr")
    assert len(calls) == 1
    with pytest.raises(BackendUnavailableError, match="offline"):
        ModelManager(tmp_path, offline=True).prepare("paddleocr")


def test_interrupted_download_is_not_activated_and_can_resume(tmp_path, monkeypatch):
    calls = []

    def download(self, name, staging):
        calls.append(name)
        if len(calls) == 1:
            (staging / "partial").write_bytes(b"partial")
            raise OSError("connection interrupted")
        assert (staging / "partial").exists()
        write_fixture(name, staging)

    monkeypatch.setattr(ModelManager, "_download", download)
    name = "doclayout-yolo"
    with pytest.raises(BackendUnavailableError, match="interrupted"):
        ModelManager(tmp_path)._prepare_model(name)
    assert not (tmp_path / name / MODELS[name].revision).exists()
    profile = ModelManager(tmp_path)._prepare_model(name)
    profile.inventory().verify(profile.root)


def test_concurrent_preparation_downloads_once(tmp_path, monkeypatch):
    calls = []

    def download(self, name, staging):
        calls.append(name)
        write_fixture(name, staging)

    monkeypatch.setattr(ModelManager, "_download", download)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(lambda _: ModelManager(tmp_path)._prepare_model("doclayout-yolo"), range(2))
        )
    assert calls == ["doclayout-yolo"]
    assert results[0].root == results[1].root


def test_corrupt_cache_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(
        ModelManager, "_download", lambda self, name, staging: write_fixture(name, staging)
    )
    profile = ModelManager(tmp_path)._prepare_model("doclayout-yolo")
    (profile.root / "weights.bin").write_bytes(b"corrupt")
    with pytest.raises(BackendUnavailableError, match="checksum"):
        ModelManager(tmp_path, offline=True)._prepare_model("doclayout-yolo")


def test_same_manager_revalidates_before_runtime_reload(tmp_path, monkeypatch):
    monkeypatch.setattr(
        ModelManager, "_download", lambda self, name, staging: write_fixture(name, staging)
    )
    manager = ModelManager(tmp_path)
    profile = manager._prepare_model("doclayout-yolo")
    (profile.root / "weights.bin").write_bytes(b"changed after preparation")
    with pytest.raises(BackendUnavailableError, match="checksum"):
        manager._prepare_model("doclayout-yolo")


def test_verified_provenance_is_not_reread_from_modified_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(
        ModelManager, "_download", lambda self, name, staging: write_fixture(name, staging)
    )
    manager = ModelManager(tmp_path)
    profile = manager._prepare_model("doclayout-yolo")
    fingerprint = profile.inventory().fingerprint()
    (profile.root / "manifest.json").write_text("{}", encoding="utf-8")
    assert profile.inventory().fingerprint() == fingerprint
    with pytest.raises(BackendUnavailableError):
        manager._prepare_model("doclayout-yolo")


def test_runtime_reuse_and_eviction():
    closed = []

    class Resource:
        def close(self):
            closed.append(True)

    cache = RuntimeCache()
    cache.select("glmocr")
    original = cache.acquire("recognizer", Resource)
    assert cache.acquire("recognizer", Resource) is original
    cache.select("paddleocr")
    assert closed == [True]
    assert not cache.entries
    cache.close()


def test_verified_cache_does_not_need_write_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(
        ModelManager, "_download", lambda self, name, staging: write_fixture(name, staging)
    )
    ModelManager(tmp_path)._prepare_model("doclayout-yolo")

    def forbidden(*args, **kwargs):
        raise AssertionError("Existing cache must work without writes")

    monkeypatch.setattr("filelock.FileLock", forbidden)
    ModelManager(tmp_path, offline=True)._prepare_model("doclayout-yolo")


def test_invalid_download_never_becomes_active(tmp_path, monkeypatch):
    def download(self, name, staging):
        write_fixture(name, staging)
        (staging / "weights.bin").write_bytes(b"wrong")

    monkeypatch.setattr(ModelManager, "_download", download)
    with pytest.raises(BackendUnavailableError, match="checksum"):
        ModelManager(tmp_path)._prepare_model("doclayout-yolo")
    assert not (tmp_path / "doclayout-yolo" / MODELS["doclayout-yolo"].revision).exists()
