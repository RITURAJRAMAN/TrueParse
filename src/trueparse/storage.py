"""Bounded job artifacts and crash-resumable expiration."""

import re
import stat
import time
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
        or (not directory and info.st_nlink != 1)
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
