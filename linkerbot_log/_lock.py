"""Small cross-platform advisory file locks used by the log quota and run liveness."""

from __future__ import annotations

import errno
import os
from pathlib import Path
import time

if os.name == "nt":
    import msvcrt
else:
    import fcntl


class FileLock:
    """Hold an exclusive lock on one byte of a file."""

    def __init__(self, path):
        self.path = Path(path)
        self._fd = None

    def acquire(self, *, blocking=True, timeout=None):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            if os.fstat(fd).st_size == 0:
                os.write(fd, b"\0")
            deadline = None if timeout is None else time.monotonic() + timeout
            while True:
                try:
                    self._lock_fd(fd, blocking=False)
                    self._fd = fd
                    return True
                except OSError as exc:
                    busy = exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK) or os.name == "nt"
                    if not blocking or not busy:
                        raise
                    if deadline is not None and time.monotonic() >= deadline:
                        os.close(fd)
                        return False
                    time.sleep(0.05)
        except BaseException:
            os.close(fd)
            raise

    @staticmethod
    def _lock_fd(fd, *, blocking):
        if os.name == "nt":
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(fd, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))

    def release(self):
        fd, self._fd = self._fd, None
        if fd is None:
            return
        try:
            if os.name == "nt":
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            try:
                os.close(fd)
            except OSError:
                pass

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *_exc):
        self.release()


def is_locked(path):
    """Return whether another holder currently owns the lock, without waiting."""
    path = Path(path)
    if not path.is_file():
        return False
    lock = FileLock(path)
    try:
        if not lock.acquire(blocking=False):
            return True
    except OSError:
        return True
    lock.release()
    return False
