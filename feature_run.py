"""Coordinate readers and writers of a Robin feature directory on Linux."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import tempfile

SUMMARY_NAME = "FEATURE_EXTRACTION_SUMMARY.json"


@contextmanager
def feature_lock(root, *, writing):
    if writing:
        root.mkdir(parents=True, exist_ok=True)
    lock = root / ".robin-features.lock"
    if writing:
        fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o664)
    else:
        try:
            fd = os.open(lock, os.O_RDONLY)
        except FileNotFoundError:
            fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o664)
    try:
        try:
            mode = fcntl.LOCK_EX if writing else fcntl.LOCK_SH
            fcntl.flock(fd, mode | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Feature directory is in use: {root}. Retry after the other job exits.") from exc
        yield
    finally:
        os.close(fd)


def write_summary(root, report):
    fd, name = tempfile.mkstemp(prefix=".feature-summary-", dir=root)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
        os.replace(name, root / SUMMARY_NAME)
    finally:
        Path(name).unlink(missing_ok=True)
