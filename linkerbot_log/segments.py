"""Preallocated text segments with no allocation on the caller's thread."""

from __future__ import annotations

import os
from pathlib import Path

EVENT_SEGMENT_BYTES = 1 * 1024**2
CONSOLE_SEGMENT_BYTES = 1 * 1024**2


class ReservedTextWriter:
    def __init__(self, quota, directory, prefix, suffix, *, capacity, protect=(),
                 line_oriented=False):
        self.quota = quota
        self.directory = Path(directory)
        self.prefix = prefix
        self.suffix = suffix
        self.capacity = int(capacity)
        self.protect = set(protect)
        self.line_oriented = line_oriented
        self._index = 0
        self._file = None
        self._offset = 0
        self.disabled = False
        self.truncated = False

    def _open_segment(self):
        while True:
            self._index += 1
            path = self.directory / f"{self.prefix}-{self._index:06d}{self.suffix}"
            if not self.quota.allocate(path, self.capacity, protect=self.protect):
                self.disabled = True
                self.truncated = True
                return False
            try:
                self._file = open(path, "r+b", buffering=0)
            except OSError:
                self.disabled = True
                self.truncated = True
                return False
            self._offset = 0
            return True

    def _close_segment(self):
        file, self._file = self._file, None
        if file is None:
            return
        try:
            file.flush()
            file.truncate(self._offset)
        except OSError:
            pass
        finally:
            try:
                file.close()
            except OSError:
                pass

    def write_text(self, text):
        if self.disabled:
            return False
        data = str(text).encode("utf-8", "replace")
        if not data:
            return True
        while data:
            if self._file is None and not self._open_segment():
                return False
            room = self.capacity - self._offset
            if room <= 0:
                self._close_segment()
                continue
            if self.line_oriented and len(data) > room and self._offset:
                self._close_segment()
                continue
            chunk, data = data[:room], data[room:]
            try:
                self._file.seek(self._offset)
                self._file.write(chunk)
            except OSError:
                self.disabled = True
                self.truncated = True
                self._close_segment()
                return False
            self._offset += len(chunk)
        return True

    def close(self):
        self._close_segment()


def read_text_segment(path):
    """Read only the written prefix of a preallocated text segment."""
    try:
        with open(path, "rb") as stream:
            data = stream.read()
    except OSError:
        return ""
    end = data.find(b"\0")
    if end >= 0:
        data = data[:end]
    return data.decode("utf-8", "replace")
