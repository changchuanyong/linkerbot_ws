"""Disk quota shared by every process writing below one log root.

Space is reserved by creating a file already sized to the reservation.  File sizes
are therefore the ledger: a crash leaves an honest, bounded reservation behind
instead of a stale counter that another process has to trust.
"""

from __future__ import annotations

import os
from pathlib import Path
import threading
import time

from ._lock import FileLock, is_locked

DEFAULT_LIMIT = 10 * 1024**3
ORPHAN_GRACE_SECONDS = 24 * 60 * 60


def _configured_limit():
    raw = os.environ.get("LINKERBOT_LOG_MAX_BYTES")
    if raw:
        try:
            value = int(raw)
        except ValueError:
            value = 0
        if value > 0:
            return value
    return DEFAULT_LIMIT


def _file_size(path):
    try:
        return path.stat().st_size
    except OSError:
        return 0


class Quota:
    _process_locks = {}
    _process_locks_guard = threading.Lock()

    def __init__(self, root, *, limit=None):
        self.root = Path(root)
        self.limit = _configured_limit() if limit is None else int(limit)
        key = str(self.root.resolve())
        with self._process_locks_guard:
            self._thread_lock = self._process_locks.setdefault(key, threading.Lock())
        self._lock_path = self.root / ".quota.lock"

    def _locked(self):
        quota = self

        class _Context:
            def __enter__(self):
                quota._thread_lock.acquire()
                quota._file_lock = FileLock(quota._lock_path)
                quota._file_lock.acquire()
                return quota

            def __exit__(self, *_exc):
                try:
                    quota._file_lock.release()
                finally:
                    quota._thread_lock.release()

        return _Context()

    def total_bytes(self):
        total = 0
        if not self.root.exists():
            return 0
        for directory, _dirs, files in os.walk(self.root, followlinks=False):
            for name in files:
                path = Path(directory) / name
                if path == self._lock_path or path.is_symlink():
                    continue
                total += _file_size(path)
        return total

    def allocate(self, path, size, *, protect=()):
        """Create *path* at *size* bytes, or return False without creating it."""
        path = Path(path)
        size = int(size)
        if size <= 0:
            return False
        protect = {str(item) for item in protect}
        try:
            with self._locked():
                total = self.total_bytes()
                if total + size > self.limit:
                    freed = self._evict(total + size - self.limit, protect)
                    total -= freed
                if total + size > self.limit:
                    return False
                path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
                except FileExistsError:
                    return False
                try:
                    os.ftruncate(fd, size)
                except BaseException:
                    os.close(fd)
                    try:
                        path.unlink()
                    except OSError:
                        pass
                    raise
                os.close(fd)
                return True
        except OSError:
            return False

    def _evict(self, needed, protect):
        runs = self.root / "runs"
        if not runs.is_dir():
            return 0
        now = time.time()
        candidates = []
        for run in runs.iterdir():
            if not run.is_dir() or run.name in protect or run.is_symlink():
                continue
            if is_locked(run / "lock"):
                continue
            ended = (run / "ended").is_file()
            if not ended:
                try:
                    age = now - run.stat().st_mtime
                except OSError:
                    continue
                if age < ORPHAN_GRACE_SECONDS:
                    continue
            try:
                run_mtime = run.stat().st_mtime
            except OSError:
                continue
            for path in run.rglob("*"):
                if not path.is_file() or path.is_symlink() or path.name == "lock":
                    continue
                candidates.append((self._priority(path), run_mtime, _file_size(path), path))
        candidates.sort(key=lambda item: (item[0], item[1], str(item[3])))
        freed = 0
        for _priority, _mtime, size, path in candidates:
            if freed >= needed:
                break
            try:
                path.unlink()
            except OSError:
                continue
            freed += size
            self._remove_empty_dirs(path.parent)
        return freed

    @staticmethod
    def _priority(path):
        name = path.name
        if name.startswith("console-"):
            return 0
        if name.startswith("events-"):
            return 1
        if name in {"run.json", "ended"}:
            return 2
        if name in {"plan.jsonl", "result.json"}:
            return 3
        if name.startswith("execution"):
            return 4
        return 5

    def _remove_empty_dirs(self, directory):
        runs = self.root / "runs"
        while directory != self.root and directory != runs and runs in directory.parents:
            try:
                directory.rmdir()
            except OSError:
                return
            directory = directory.parent
