import os
import socket
import tempfile
from pathlib import Path

import pytest

from trueparse.storage import checked_path, result_path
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
