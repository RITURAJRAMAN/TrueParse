"""Bounded job artifacts and crash-resumable expiration."""

import os
import re
import stat
import time
import uuid
from pathlib import Path

from .exceptions import StorageLimitError

JOB_ID = re.compile(r"[0-9a-f]{32}")
ARTIFACT = re.compile(r"source\.pdf|(?:result|complete)-\d+\.(?:json|tmp)|\.trueparse-[\w-]+")
RESULT_NAME = re.compile(r"result-\d+\.json")


def checked_path(path: Path, *, directory=False, missing_ok=False):
    """Reject links, junctions, special files and multiply linked artifacts."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        if missing_ok:
            return path
        raise
    expected = stat.S_ISDIR if directory else stat.S_ISREG
    if (
        not expected(info.st_mode)
        or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        or (not directory and info.st_nlink > 1)
        or (not directory and info.st_nlink == 0 and not (os.name == "nt" and missing_ok))
    ):
        raise OSError("Unsafe managed storage entry.")
    return path


def job_directory(root, job_id):
    if not JOB_ID.fullmatch(job_id):
        raise OSError("Invalid managed job identifier.")
    return checked_path(root / job_id, directory=True)


def result_path(root, job_id, name):
    if not RESULT_NAME.fullmatch(name):
        raise OSError("Invalid managed result name.")
    return checked_path(job_directory(root, job_id) / name)


def open_result(root, job_id, name):
    """Open a validated result and verify the opened file before reading it."""
    if not isinstance(job_id, str) or not JOB_ID.fullmatch(job_id):
        raise OSError("Invalid managed job identifier.")
    if not isinstance(name, str) or not RESULT_NAME.fullmatch(name):
        raise OSError("Invalid managed result name.")
    # Reconstruct both components from typed values rather than user-supplied paths.
    job_component = uuid.UUID(hex=job_id).hex
    attempt = int(name[len("result-") : -len(".json")])
    filename = f"result-{attempt}.json"
    if filename != name:
        raise OSError("Invalid managed result name.")
    if os.name == "nt":
        return _open_windows_result(root, job_component, filename)
    root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        directory_fd = os.open(
            job_component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root_fd
        )
        try:
            fd = os.open(filename, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        os.close(root_fd)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise OSError("Unsafe managed result.")
        return os.fdopen(fd, "r", encoding="utf-8")
    except BaseException:
        os.close(fd)
        raise


def _open_windows_result(root, job_component, filename):
    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.GetFinalPathNameByHandleW.argtypes = [
        wintypes.HANDLE,
        wintypes.LPWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
    ]
    kernel.GetFinalPathNameByHandleW.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    expected = os.path.normcase(os.path.abspath(root / job_component / filename))
    handle = kernel.CreateFileW(
        str(root / job_component / filename),
        0x80000000,
        0x7,
        None,
        3,
        0x00200000,
        None,
    )
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:

        class AttributeTagInfo(ctypes.Structure):
            _fields_ = [("attributes", wintypes.DWORD), ("reparse_tag", wintypes.DWORD)]

        kernel.GetFileInformationByHandleEx.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            wintypes.LPVOID,
            wintypes.DWORD,
        ]
        kernel.GetFileInformationByHandleEx.restype = wintypes.BOOL
        attributes = AttributeTagInfo()
        if not kernel.GetFileInformationByHandleEx(
            handle, 9, ctypes.byref(attributes), ctypes.sizeof(attributes)
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        if attributes.attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise OSError("Unsafe managed result.")
        size = kernel.GetFinalPathNameByHandleW(handle, None, 0, 0)
        if not size:
            raise ctypes.WinError(ctypes.get_last_error())
        path = ctypes.create_unicode_buffer(size + 1)
        if not kernel.GetFinalPathNameByHandleW(handle, path, len(path), 0):
            raise ctypes.WinError(ctypes.get_last_error())
        actual = path.value
        if actual.startswith("\\\\?\\UNC\\"):
            actual = "\\\\" + actual[8:]
        elif actual.startswith("\\\\?\\"):
            actual = actual[4:]
        if os.path.normcase(actual) != expected:
            raise OSError("Managed result is outside its expected location.")
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
        handle = None
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise OSError("Unsafe managed result.")
            return os.fdopen(fd, "r", encoding="utf-8")
        except BaseException:
            os.close(fd)
            raise
    finally:
        if handle is not None:
            kernel.CloseHandle(handle)


def managed_files(directory: Path, *, strict=False):
    if not JOB_ID.fullmatch(directory.name):
        if strict:
            raise OSError("Invalid managed job identifier.")
        return
    try:
        checked_path(directory, directory=True)
    except FileNotFoundError:
        return
    except OSError:
        if strict:
            raise
        return
    for item in directory.iterdir():
        if ARTIFACT.fullmatch(item.name):
            try:
                yield checked_path(item)
            except FileNotFoundError:
                continue
            except OSError:
                if strict:
                    raise


def remaining_bytes(root, limit):
    if limit is None:
        return None
    used = sum(
        item.stat().st_size
        for folder in root.iterdir()
        for item in managed_files(folder)
        if item.name == "source.pdf" or item.name.startswith("result-")
    )
    return max(0, limit - used)


def require_space(root, limit, requested):
    remaining = remaining_bytes(root, limit)
    if remaining is not None and requested > remaining:
        raise StorageLimitError("Job storage quota exceeded.")


def expire(store, age_seconds, *, dry_run=False, reuse_keys=False):
    with store.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        now = time.time()
        jobs = [
            row[0]
            for row in db.execute(
                "SELECT id FROM jobs WHERE state IN ('succeeded','partial','failed','cancelled') "
                "AND purged IS NULL AND COALESCE(finished,created)<=?",
                (now - age_seconds,),
            )
        ]
        if dry_run:
            return jobs
        db.executemany("UPDATE jobs SET purged=? WHERE id=?", ((now, job) for job in jobs))
        if reuse_keys:
            db.execute(
                "DELETE FROM submissions WHERE (batch=0 AND result_id IN "
                "(SELECT id FROM jobs WHERE purged IS NOT NULL)) OR "
                "(batch=1 AND EXISTS (SELECT 1 FROM jobs WHERE batch_id=result_id) "
                "AND NOT EXISTS (SELECT 1 FROM jobs WHERE batch_id=result_id AND purged IS NULL))"
            )
    failure = None
    with store.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        pending = [
            row[0]
            for row in db.execute(
                "SELECT id FROM jobs WHERE purged IS NOT NULL AND artifacts_removed=0"
            )
        ]
        for job in pending:
            try:
                for item in managed_files(store.root / job, strict=True):
                    item.unlink(missing_ok=True)
            except OSError as error:
                if failure is None:
                    failure = (job, error)
                continue
            db.execute("UPDATE jobs SET artifacts_removed=1 WHERE id=?", (job,))
    if failure is not None:
        job, error = failure
        raise OSError(f"Artifact cleanup remains pending for job {job}.") from error
    return jobs
