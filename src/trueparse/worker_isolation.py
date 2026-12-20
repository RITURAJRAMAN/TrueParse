"""Worker-local privacy controls. OS sandboxing remains a deployment concern."""

import os
import socket
import sys
import tempfile
from contextlib import contextmanager

TEMP_KEYS = ("TMPDIR", "TEMP", "TMP")


def restrict_network(event, args):
    if (
        event in {"socket.connect", "socket.sendto", "socket.bind"}
        and args[0].family in {socket.AF_INET, socket.AF_INET6}
    ) or event in {
        "socket.getaddrinfo",
        "socket.gethostbyname",
        "socket.gethostbyaddr",
        "socket.getnameinfo",
    }:
        raise PermissionError("Worker network access is disabled.")


def configure_worker():
    if os.name != "nt":
        os.umask(0o077)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        DO_NOT_TRACK="1",
        PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="True",
    )
    scratch = os.environ.get("TRUEPARSE_WORKER_SCRATCH")
    if scratch:
        os.environ.setdefault("XDG_CACHE_HOME", os.path.join(scratch, ".cache"))
        os.environ.setdefault("HF_HOME", os.path.join(scratch, ".huggingface"))
        os.environ.setdefault("PADDLE_PDX_CACHE_HOME", os.path.join(scratch, ".paddlex"))
        os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(scratch, ".yolo"))
    sys.addaudithook(restrict_network)


@contextmanager
def job_scratch():
    with tempfile.TemporaryDirectory(prefix="job-") as directory:
        previous = {key: os.environ.get(key) for key in TEMP_KEYS}
        previous_tempdir = tempfile.tempdir
        try:
            os.environ.update(dict.fromkeys(TEMP_KEYS, directory))
            tempfile.tempdir = directory
            yield
        finally:
            tempfile.tempdir = previous_tempdir
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
