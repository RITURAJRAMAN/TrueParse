"""Supervision of the persistent parsing subprocess."""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import tempfile
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

from .limits import (
    DEFAULT_JOB_TIMEOUT,
    DEFAULT_WORKER_MEMORY_MB,
)
from .processes import kill_process_tree, process_tree_cpu, process_tree_rss
from .storage import checked_path, job_directory, managed_files
from .worker_isolation import TEMP_KEYS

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
        max_cpu_seconds=None,
    ):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        if not math.isfinite(max_memory_mb) or max_memory_mb <= 0:
            raise ValueError("max_memory_mb must be finite and positive")
        self.store, self.timeout = store, timeout
        self.cache_dir = str(Path(cache_dir).resolve()) if cache_dir else None
        self.device, self.max_memory_mb = device, max_memory_mb
        if max_cpu_seconds is not None and (
            not math.isfinite(max_cpu_seconds) or max_cpu_seconds <= 0
        ):
            raise ValueError("max_cpu_seconds must be finite and positive")
        self.max_cpu_seconds = max_cpu_seconds
        self.scratch = None
        self.stop_event = threading.Event()
        self.thread = self.lock = self.child = None

    def start(self):
        if self.lock is not None:
            raise RuntimeError("Coordinator is already started")
        self.lock = checked_path(self.store.root / "coordinator.lock", missing_ok=True).open("a+b")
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
        scratch, self.scratch = self.scratch, None
        try:
            if child:
                kill_process_tree(child)
                if child.stdin:
                    child.stdin.close()
        finally:
            if scratch:
                scratch.cleanup()

    def _discard_unpublished(self, job):
        """Remove files for a terminated attempt while preserving the original input."""
        directory = job_directory(self.store.root, job["id"])
        for path in managed_files(directory, strict=True):
            if path.name not in {"source.pdf", ".trueparse-job"}:
                path.unlink(missing_ok=True)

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
        self.scratch = tempfile.TemporaryDirectory(prefix=".worker-", dir=self.store.root)
        env = {**os.environ, **dict.fromkeys(TEMP_KEYS, self.scratch.name)}
        env["TRUEPARSE_WORKER_SCRATCH"] = self.scratch.name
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
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    def run(self):
        import psutil

        try:
            next_cleanup = 0.0
            while not self.stop_event.is_set():
                if self.store.retention_seconds is not None and time.monotonic() >= next_cleanup:
                    next_cleanup = time.monotonic() + 60
                    try:
                        self.store.cleanup(self.store.retention_seconds)
                    except (OSError, sqlite3.OperationalError):
                        LOGGER.warning("Could not expire job artifacts. Cleanup will retry.")
                job = self._claim()
                if job is None:
                    self.stop_event.wait(0.1)
                    continue
                if job["mode"] not in self.store.enabled_modes:
                    self.store.finish(job["id"], "failed", "MODE_DISABLED", attempt=job["attempt"])
                    continue
                result_name = f"result-{job['attempt']}.json"
                try:
                    directory = job_directory(self.store.root, job["id"])
                    completion = directory / f"complete-{job['attempt']}.json"
                    self._ensure_child()
                    cpu_start = (
                        process_tree_cpu(self.child.pid) if self.max_cpu_seconds is not None else {}
                    )
                    cpu_observed = {}
                    self.child.stdin.write(
                        json.dumps(
                            {
                                "id": job["id"],
                                "result": result_name,
                                "cache_dir": self.cache_dir,
                                "device": self.device,
                                "max_storage_bytes": self.store.max_storage_bytes,
                                "max_result_bytes": self.store.max_result_bytes,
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
                            self._discard_unpublished(job)
                            if cancelled:
                                self.store.finish(job["id"], "cancelled", attempt=job["attempt"])
                            elif not self.stop_event.is_set():
                                self.store.finish(
                                    job["id"], "failed", "TIMEOUT", attempt=job["attempt"]
                                )
                            interrupted = True
                            break
                        if self.child.poll() is not None:
                            raise RuntimeError("Worker exited")
                        try:
                            over_memory = (
                                process_tree_rss(self.child.pid) > self.max_memory_mb * 1024 * 1024
                            )
                            if self.max_cpu_seconds is not None:
                                cpu_observed.update(process_tree_cpu(self.child.pid))
                                used_cpu = sum(
                                    max(0, seconds - cpu_start.get(identity, 0))
                                    for identity, seconds in cpu_observed.items()
                                )
                                if used_cpu >= self.max_cpu_seconds:
                                    self._terminate()
                                    self._discard_unpublished(job)
                                    self.store.finish(
                                        job["id"], "failed", "CPU_LIMIT", attempt=job["attempt"]
                                    )
                                    interrupted = True
                                    break
                        except psutil.NoSuchProcess:
                            raise RuntimeError("Worker exited") from None
                        if over_memory:
                            self._terminate()
                            self._discard_unpublished(job)
                            self.store.finish(
                                job["id"], "failed", "MEMORY_LIMIT", attempt=job["attempt"]
                            )
                            interrupted = True
                            break
                        self.stop_event.wait(0.05)
                    if interrupted:
                        continue
                    if self.max_cpu_seconds is not None:
                        cpu_observed.update(process_tree_cpu(self.child.pid))
                        if (
                            sum(
                                max(0, seconds - cpu_start.get(identity, 0))
                                for identity, seconds in cpu_observed.items()
                            )
                            >= self.max_cpu_seconds
                        ):
                            self._terminate()
                            self._discard_unpublished(job)
                            self.store.finish(
                                job["id"], "failed", "CPU_LIMIT", attempt=job["attempt"]
                            )
                            continue
                    completed = json.loads(checked_path(completion).read_text(encoding="utf-8"))
                    self.store.finish(
                        job["id"],
                        completed["state"],
                        completed.get("error"),
                        result_name if completed.get("result") else None,
                        attempt=job["attempt"],
                    )
                    if self.store.get(job["id"])["state"] == "cancelled":
                        self._terminate()
                        self._discard_unpublished(job)
                        continue
                    if completed["state"] == "failed":
                        self._terminate()
                        self._discard_unpublished(job)
                except Exception as error:
                    exit_code = self.child.poll() if self.child is not None else None
                    self._terminate()
                    cleanup_succeeded = True
                    try:
                        self._discard_unpublished(job)
                    except OSError:
                        cleanup_succeeded = False
                        LOGGER.exception(
                            "Unable to remove unpublished artifacts for job %s", job["id"]
                        )
                    diagnostic = f"WORKER_FAILED:{type(error).__name__}"
                    if exit_code is not None:
                        diagnostic += f":exit={exit_code}"
                    LOGGER.warning(
                        "Worker failure for job %s attempt %s (%s)",
                        job["id"],
                        job["attempt"],
                        diagnostic,
                    )
                    if not cleanup_succeeded or not self.store.retry_worker_failure(
                        job["id"], job["attempt"], diagnostic
                    ):
                        self.store.finish(job["id"], "failed", diagnostic, attempt=job["attempt"])
        except sqlite3.OperationalError:
            LOGGER.error("Coordinator stopped: job database unavailable after bounded retry")
        finally:
            self._terminate()
