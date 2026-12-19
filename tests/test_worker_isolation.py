import os
import socket
import tempfile
from pathlib import Path

import pytest

from trueparse.storage import checked_path, open_result, result_path
from trueparse.worker_isolation import job_scratch, restrict_network


def test_worker_rejects_ip_network_and_allows_unix_socket_events():
    class Socket:
        family = socket.AF_INET

    with pytest.raises(PermissionError):
        restrict_network("socket.connect", (Socket(), ("127.0.0.1", 1)))
    with pytest.raises(PermissionError):
        restrict_network("socket.getaddrinfo", ("example.invalid",))
    if hasattr(socket, "AF_UNIX"):
        connection = Socket()
        connection.family = socket.AF_UNIX
        restrict_network("socket.connect", (connection, "local.sock"))


def test_scratch_is_removed_and_process_settings_restore():
    original = tempfile.tempdir
    with job_scratch():
        scratch = Path(tempfile.gettempdir())
        assert scratch.is_dir()
        assert os.environ["TMPDIR"] == str(scratch)
        (scratch / "work.txt").write_text("fixture", encoding="utf-8")
    assert not scratch.exists()
    assert tempfile.tempdir == original or original is None


def test_managed_artifact_rejects_multiple_links_and_invalid_names(tmp_path):
    source = tmp_path / "source.pdf"
    source.write_bytes(b"fixture")
    alias = tmp_path / "alias.pdf"
    try:
        os.link(source, alias)
    except OSError:
        pytest.skip("Filesystem does not support hard links")
    with pytest.raises(OSError, match="Unsafe managed"):
        checked_path(alias)
    with pytest.raises(OSError, match="Invalid managed result"):
        result_path(tmp_path, "0" * 32, "../source.pdf")


def test_open_result_rejects_traversal_and_links(tmp_path):
    job_id = "a" * 32
    directory = tmp_path / job_id
    directory.mkdir()
    result = directory / "result-1.json"
    result.write_text('{"ok": true}', encoding="utf-8")
    with open_result(tmp_path, job_id, result.name) as stream:
        assert stream.read() == '{"ok": true}'
    for invalid_id, invalid_name in (
        ("../outside", "result-1.json"),
        (job_id, "../outside"),
        (job_id, "result-01.json"),
    ):
        with pytest.raises(OSError):
            open_result(tmp_path, invalid_id, invalid_name)
    alias = directory / "result-2.json"
    try:
        os.link(result, alias)
    except OSError:
        pytest.skip("Filesystem does not support hard links")
    with pytest.raises(OSError):
        open_result(tmp_path, job_id, alias.name)


def test_open_result_rejects_directory_replacement(tmp_path):
    job_id = "a" * 32
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "result-1.json").write_text("{}", encoding="utf-8")
    try:
        (tmp_path / job_id).symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Directory symlinks are unavailable")
    with pytest.raises(OSError):
        open_result(tmp_path, job_id, "result-1.json")
