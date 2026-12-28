"""Process-wide run session: events, captured console output, and grasp traces."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time
import traceback
from uuid import uuid4

from ._data import clean
from ._lock import FileLock
from .quota import Quota
from .segments import (
    CONSOLE_SEGMENT_BYTES,
    EVENT_SEGMENT_BYTES,
    ReservedTextWriter,
)
from .trajectory import DisabledAttempt, GraspAttempt

_ACTIVE = None
_ACTIVE_GUARD = threading.Lock()
_NOTIFY_GUARD = threading.Lock()
_NOTIFIED = set()

RUN_METADATA_BYTES = 64 * 1024
MAX_EVENT_BYTES = 32 * 1024


def default_root():
    configured = os.environ.get("LINKERBOT_LOG_DIR")
    if configured:
        return Path(configured)
    source_root = Path(__file__).resolve().parents[1]
    if (source_root / "src" / "pipe_sorting").is_dir():
        return source_root / "var" / "log"
    return Path.cwd() / "var" / "log"


def _iso(wall_ns):
    return datetime.fromtimestamp(wall_ns / 1e9, tz=timezone.utc).isoformat(
        timespec="milliseconds"
    )


def _argv(values):
    result = []
    redact = False
    for value in list(values or ()):
        text = str(value)
        if redact:
            result.append("<redacted>")
            redact = False
        elif text.startswith("-") and any(
            word in text.lower() for word in ("token", "password", "secret", "api-key")
        ):
            if "=" in text:
                result.append(text.split("=", 1)[0] + "=<redacted>")
            else:
                result.append(text)
                redact = True
        else:
            result.append(text[:2048])
    return result


def _write_json_file(path, payload, capacity):
    data = json.dumps(clean(payload), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(data) > capacity:
        data = json.dumps({"truncated": True, "bytes": len(data)}).encode("ascii")
    with open(path, "r+b", buffering=0) as stream:
        stream.write(data)
        stream.truncate(len(data))


class _EventQueue:
    def __init__(self, limit=4096):
        self.limit = limit
        self.high = deque()
        self.low = deque()
        self.closed = False
        self.dropped = 0
        self.condition = threading.Condition()

    def put(self, item, *, high=False):
        with self.condition:
            if self.closed:
                return False
            if len(self.high) + len(self.low) >= self.limit:
                if high and self.low:
                    self.low.popleft()
                    self.dropped += 1
                else:
                    self.dropped += 1
                    return False
            (self.high if high else self.low).append(item)
            self.condition.notify()
            return True

    def get(self):
        with self.condition:
            while not self.high and not self.low and not self.closed:
                self.condition.wait()
            if self.high:
                return self.high.popleft()
            if self.low:
                return self.low.popleft()
            return None

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()


class _Tee:
    def __init__(self, original, session):
        self._original = original
        self._session = session

    def write(self, text):
        written = self._original.write(text)
        try:
            self._session._console(text)
        except Exception:
            pass
        return written

    def writelines(self, lines):
        lines = list(lines)
        result = self._original.writelines(lines)
        for line in lines:
            try:
                self._session._console(line)
            except Exception:
                pass
        return result

    def flush(self):
        return self._original.flush()

    def __getattr__(self, name):
        return getattr(self._original, name)


class Session:
    def __init__(self, component, *, route=None, argv=None, root=None):
        self.component = str(component)
        self.route = route
        self.argv = list(sys.argv if argv is None else argv)
        self.root = Path(root) if root is not None else default_root()
        self.enabled = False
        self.run_id = None
        self.run_dir = None
        self.quota = None
        self._run_lock = None
        self._queue = _EventQueue()
        self._thread = None
        self._seq = 0
        self._seq_lock = threading.Lock()
        self._streams_lock = threading.Lock()
        self._attempts = set()
        self._attempts_lock = threading.Lock()
        self._tee_out = None
        self._tee_err = None
        self._original_out = sys.stdout
        self._original_err = sys.stderr
        self._notified = False
        self._notify_lock = threading.Lock()
        self._closed = False
        self._event_writer = None
        self._console_writer = None

    def _start(self):
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
            self.run_id = f"{stamp}-{self.component}-{os.getpid()}-{uuid4().hex[:8]}"
            runs = self.root / "runs"
            self.run_dir = runs / self.run_id
            self.run_dir.mkdir(parents=True)
            self._run_lock = FileLock(self.run_dir / "lock")
            self._run_lock.acquire()
            self.quota = Quota(self.root)
            metadata = self.run_dir / "run.json"
            if not self.quota.allocate(
                metadata, RUN_METADATA_BYTES, protect={self.run_id}
            ):
                raise OSError("log quota unavailable")
            _write_json_file(
                metadata,
                {
                    "schema": 1,
                    "run_id": self.run_id,
                    "component": self.component,
                    "route": self.route,
                    "argv": _argv(self.argv),
                    "cwd": os.getcwd(),
                    "pid": os.getpid(),
                    "host": socket.gethostname(),
                    "python": sys.version.split()[0],
                    "started": _iso(time.time_ns()),
                },
                RUN_METADATA_BYTES,
            )
            self.enabled = True
        except Exception:
            self.enabled = False
            if self._run_lock is not None:
                self._run_lock.release()
                self._run_lock = None
            self._notify_disabled()
            return
        self._thread = threading.Thread(
            target=self._writer_loop, name="linkerbot-log", daemon=True
        )
        self._thread.start()
        self._capture()
        self.event("session.start", route=self.route)

    def _notify_disabled(self):
        message = "运行日志未启用：日志目录不可写或空间不足；动作不受影响。\n"
        key = ("session", str(self.root))
        with _NOTIFY_GUARD:
            if key in _NOTIFIED:
                return
            _NOTIFIED.add(key)
        try:
            self._original_err.write(message)
            self._original_err.flush()
        except Exception:
            pass

    def notify_once(self, message):
        with self._notify_lock:
            if self._notified:
                return
            self._notified = True
        try:
            stream = self._original_err
            stream.write(f"[log] {message}\n")
            stream.flush()
        except Exception:
            pass
        self.event("log.gap", level="warning", message=message)

    def _capture(self):
        with self._streams_lock:
            if self._tee_out is not None:
                return
            self._tee_out = _Tee(sys.stdout, self)
            self._tee_err = _Tee(sys.stderr, self)
            sys.stdout = self._tee_out
            sys.stderr = self._tee_err

    def _restore(self):
        with self._streams_lock:
            if self._tee_out is not None and sys.stdout is self._tee_out:
                sys.stdout = self._tee_out._original
            if self._tee_err is not None and sys.stderr is self._tee_err:
                sys.stderr = self._tee_err._original
            self._tee_out = None
            self._tee_err = None

    def _console(self, text):
        if not self.enabled or self._closed:
            return
        self._queue.put(("console", str(text)), high=False)

    def event(self, name, *, level="info", message="", **data):
        if not self.enabled or self._closed:
            return
        try:
            with self._seq_lock:
                seq = self._seq
                self._seq += 1
            wall_ns = time.time_ns()
            record = {
                "schema": 1,
                "seq": seq,
                "time": _iso(wall_ns),
                "mono_ns": time.monotonic_ns(),
                "run_id": self.run_id,
                "component": self.component,
                "level": str(level),
                "event": str(name),
                "message": str(message)[:2048],
                "data": clean(data),
            }
            line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            if len(line.encode("utf-8")) > MAX_EVENT_BYTES:
                record["data"] = {"truncated": True}
                line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            high = str(level) in {"warning", "error", "critical"}
            self._queue.put(("event", line), high=high)
        except Exception:
            pass

    def begin_grasp(self, route, *, plan=None, metadata=None):
        if not self.enabled:
            self.notify_once("抓取轨迹未记录：运行日志未启用。")
            return DisabledAttempt()
        attempt = GraspAttempt(self, route, plan=plan, metadata=metadata)
        if attempt.enabled:
            with self._attempts_lock:
                self._attempts.add(attempt)
        return attempt

    def _attempt_finished(self, attempt):
        with self._attempts_lock:
            self._attempts.discard(attempt)

    def _writer_loop(self):
        try:
            events = ReservedTextWriter(
                self.quota,
                self.run_dir,
                "events",
                ".jsonl",
                capacity=EVENT_SEGMENT_BYTES,
                protect={self.run_id},
                line_oriented=True,
            )
            console = ReservedTextWriter(
                self.quota,
                self.run_dir,
                "console",
                ".log",
                capacity=CONSOLE_SEGMENT_BYTES,
                protect={self.run_id},
            )
            self._event_writer, self._console_writer = events, console
            while True:
                item = self._queue.get()
                if item is None:
                    break
                kind, payload = item
                if kind == "event":
                    events.write_text(payload)
                else:
                    console.write_text(payload)
            events.close()
            console.close()
        except Exception:
            pass

    def _close_writer(self):
        self._queue.close()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=3.0)
            if not thread.is_alive():
                self._thread = None

    def close(self, outcome="ok", *, exit_code=None):
        if self._closed:
            return
        try:
            with self._attempts_lock:
                attempts = list(self._attempts)
            for attempt in attempts:
                attempt.finish("incomplete", reason="session closed before result")
            self._restore()
            self.event("session.end", outcome=outcome, exit_code=exit_code,
                       dropped=self._queue.dropped)
            self._closed = True
            self._close_writer()
        except Exception:
            pass
        finally:
            try:
                if self.enabled and self.run_dir is not None:
                    (self.run_dir / "ended").write_text(
                        f"{outcome}\n", encoding="utf-8"
                    )
            except OSError:
                pass
            if self._run_lock is not None:
                self._run_lock.release()
                self._run_lock = None

    def __enter__(self):
        global _ACTIVE
        with _ACTIVE_GUARD:
            if _ACTIVE is not None:
                self._nested = True
                return _ACTIVE
            self._nested = False
            _ACTIVE = self
        self._start()
        return self

    def __exit__(self, exc_type, exc, tb):
        global _ACTIVE
        if getattr(self, "_nested", False):
            return False
        outcome = "ok"
        code = None
        if exc_type is not None:
            if issubclass(exc_type, KeyboardInterrupt):
                outcome = "interrupted"
                self.event("session.interrupt", level="warning", message="KeyboardInterrupt")
            elif issubclass(exc_type, SystemExit):
                code = exc.code if exc is not None else None
                outcome = "exit"
                self.event("session.exit", level="warning" if code not in (0, None) else "info",
                           exit_code=code)
            else:
                outcome = "error"
                self.event(
                    "error",
                    level="error",
                    message=f"{exc_type.__name__}: {exc}",
                    traceback="".join(traceback.format_exception(exc_type, exc, tb))[-16384:],
                )
        try:
            self.close(outcome, exit_code=code)
        finally:
            with _ACTIVE_GUARD:
                if _ACTIVE is self:
                    _ACTIVE = None
        return False


class _SessionContext:
    def __init__(self, session):
        self.session = session

    def __enter__(self):
        return self.session.__enter__()

    def __exit__(self, *exc):
        return self.session.__exit__(*exc)


def session(component, *, route=None, argv=None, root=None):
    return _SessionContext(Session(component, route=route, argv=argv, root=root))


def current():
    return _ACTIVE


def event(name, **kwargs):
    active = _ACTIVE
    if active is not None:
        active.event(name, **kwargs)


def begin_grasp(route, **kwargs):
    active = _ACTIVE
    if active is None:
        return DisabledAttempt()
    return active.begin_grasp(route, **kwargs)
