"""Supervision of the persistent parsing subprocess."""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

from .limits import (
    DEFAULT_JOB_TIMEOUT,
    DEFAULT_WORKER_MEMORY_MB,
)
from .processes import kill_process_tree, process_tree_rss

if TYPE_CHECKING:
    from .jobs import JobStore

LOGGER = logging.getLogger(__name__)


class JobWorker:
    """One supervised persistent process; killed and replaced on timeout/cancel."""

    def __init__(
        self,
        store: JobStore,
        timeout: float = DEFAULT_JOB_TIMEOUT,
        *,
        cache_dir=None,
        device="auto",
        max_memory_mb=DEFAULT_WORKER_MEMORY_MB,
    ):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        if not math.isfinite(max_memory_mb) or max_memory_mb <= 0:
            raise ValueError("max_memory_mb must be finite and positive")
        self.store, self.timeout = store, timeout
        self.cache_dir = str(Path(cache_dir).resolve()) if cache_dir else None
        self.device, self.max_memory_mb = device, max_memory_mb
        self.stop_event = threading.Event()
        self.thread = self.lock = self.child = None

    def start(self):
        if self.lock is not None:
            raise RuntimeError("Coordinator is already started")
        self.lock = (self.store.root / "coordinator.lock").open("a+b")
        try:
            self.lock.write(b"0")
            self.lock.flush()
            self.lock.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(self.lock.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise RuntimeError("Another coordinator owns this data directory.") from None
            self.store.recover()
            self.stop_event.clear()
            self.thread = threading.Thread(
                target=self.run, name="trueparse-coordinator", daemon=True
            )
            self.thread.start()
        except Exception:
            self.stop_event.set()
            self.thread = None
            self.lock.close()
            self.lock = None
            raise

    def _claim(self):
        for attempt in range(4):
            try:
                return self.store.claim()
            except sqlite3.OperationalError as error:
                code = getattr(error, "sqlite_errorcode", None)
                retryable = (
                    code is not None and code & 255 in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}
                ) or str(error) in {"database is locked", "database table is locked"}
                if not retryable or attempt == 3:
                    raise
                if self.stop_event.wait(0.1 * 2**attempt):
                    return None

    def _terminate(self):
        child, self.child = self.child, None
        if child:
            kill_process_tree(child)
            if child.stdin:
                child.stdin.close()

    def stop(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join()
        if self.lock:
            self.lock.close()
            self.lock = None

    def _ensure_child(self):
        import subprocess
        import sys

        import psutil

        if self.child and self.child.poll() is None:
            return
        self._terminate()
        self.child = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "trueparse.worker",
                str(self.store.root),
                str(os.getpid()),
                str(psutil.Process().create_time()),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    def run(self):
        import psutil

        try:
            while not self.stop_event.is_set():
                job = self._claim()
                if job is None:
                    self.stop_event.wait(0.1)
                    continue
                if job["mode"] not in self.store.enabled_modes:
                    self.store.finish(job["id"], "failed", "MODE_DISABLED")
                    continue
                result_name = f"result-{job['attempt']}.json"
                completion = self.store.root / job["id"] / f"complete-{job['attempt']}.json"
                try:
                    self._ensure_child()
                    self.child.stdin.write(
                        json.dumps(
                            {
                                "id": job["id"],
                                "result": result_name,
                                "cache_dir": self.cache_dir,
                                "device": self.device,
                            }
                        )
                        + "\n"
                    )
                    self.child.stdin.flush()
                    started = time.monotonic()
                    interrupted = False
                    while not completion.exists():
                        cancelled = self.store.get(job["id"])["state"] == "cancel_requested"
                        timeout = time.monotonic() - started > self.timeout
                        if cancelled or timeout or self.stop_event.is_set():
                            self._terminate()
                            if cancelled:
                                self.store.finish(job["id"], "cancelled")
                            elif not self.stop_event.is_set():
                                self.store.finish(job["id"], "failed", "TIMEOUT")
                            interrupted = True
                            break
                        if self.child.poll() is not None:
                            raise RuntimeError("Worker exited")
                        try:
                            over_memory = (
                                process_tree_rss(self.child.pid) > self.max_memory_mb * 1024 * 1024
                            )
                        except psutil.NoSuchProcess:
                            raise RuntimeError("Worker exited") from None
                        if over_memory:
                            self._terminate()
                            self.store.finish(job["id"], "failed", "MEMORY_LIMIT")
                            interrupted = True
                            break
                        self.stop_event.wait(0.05)
                    if interrupted:
                        continue
                    completed = json.loads(completion.read_text(encoding="utf-8"))
                    self.store.finish(
                        job["id"],
                        completed["state"],
                        completed.get("error"),
                        result_name if completed.get("result") else None,
                    )
                    if completed["state"] == "failed":
                        self._terminate()
                except Exception:
                    self._terminate()
                    self.store.finish(job["id"], "failed", "WORKER_FAILED")
        except sqlite3.OperationalError:
            LOGGER.error("Coordinator stopped: job database unavailable after bounded retry")
        finally:
            self._terminate()
