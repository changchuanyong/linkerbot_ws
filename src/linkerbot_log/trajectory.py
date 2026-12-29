"""Grasp attempts: a plan, a preallocated command/feedback trace, and a result."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import mmap
import os
from pathlib import Path
import struct
import threading
import time
from uuid import uuid4

from ._data import clean

HEADER_SIZE = 64
HEADER = struct.Struct("<8sIIQQ16s")
MAGIC = b"LBTRACE1"
RECORD = struct.Struct("<4sBBHQQQ24d64s")
RECORD_MAGIC = b"LBR1"
RECORD_SIZE = RECORD.size
PLAN_BYTES = 2 * 1024**2
RESULT_BYTES = 64 * 1024
TRACE_BYTES = 8 * 1024**2

ARM_JOINTS_COMMAND = 1
ARM_POSE_COMMAND = 2
HAND_COMMAND = 3
ARM_JOINTS_FEEDBACK = 4
ARM_POSE_FEEDBACK = 5
HAND_FEEDBACK = 6
STAGE = 7
NOTE = 8

SIDES = {None: 0, "left": 1, "right": 2, "both": 3}


def _now():
    return time.time_ns(), time.monotonic_ns()


def _write_reserved_json(path, payload, capacity):
    data = json.dumps(clean(payload), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(data) > capacity:
        data = json.dumps(
            {"truncated": True, "bytes": len(data)}, separators=(",", ":")
        ).encode("ascii")
    try:
        with open(path, "r+b", buffering=0) as stream:
            stream.write(data)
            stream.truncate(len(data))
        return True
    except OSError:
        return False


def _label(text):
    raw = str(text).encode("utf-8", "replace")[:64]
    return raw.ljust(64, b"\0")


class GraspAttempt:
    def __init__(self, session, route, *, plan=None, metadata=None):
        self.session = session
        self.route = str(route)
        self.attempt_id = (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + "-"
            + uuid4().hex[:12]
        )
        self.directory = session.run_dir / "trajectories" / self.attempt_id
        self.enabled = False
        self.plan_truncated = False
        self.truncated = False
        self._lock = threading.RLock()
        self._finished = False
        self._mm = None
        self._stream = None
        self._offset = HEADER_SIZE
        self._seq = 0
        self._max_records = (TRACE_BYTES - HEADER_SIZE) // RECORD_SIZE
        self._plan_path = self.directory / "plan.jsonl"
        self._result_path = self.directory / "result.json"
        self._trace_path = self.directory / "execution.tlog"
        self._started_ns, self._started_mono = _now()
        self._allocate()
        if self.enabled:
            self._write_plan(plan)
            self._write_header()

    def _allocate(self):
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
        except OSError:
            self._disable()
            return
        protect = {self.session.run_id}
        allocations = (
            (self._trace_path, TRACE_BYTES),
            (self._plan_path, PLAN_BYTES),
            (self._result_path, RESULT_BYTES),
        )
        created = []
        for path, size in allocations:
            if not self.session.quota.allocate(path, size, protect=protect):
                for old in created:
                    try:
                        old.unlink()
                    except OSError:
                        pass
                self._disable()
                return
            created.append(path)
        try:
            self._stream = open(self._trace_path, "r+b", buffering=0)
            self._mm = mmap.mmap(self._stream.fileno(), 0)
        except (OSError, ValueError):
            self._close_mapping()
            for path in created:
                try:
                    path.unlink()
                except OSError:
                    pass
            self._disable()
            return
        self.enabled = True

    def _disable(self):
        self.enabled = False
        self.session.notify_once("抓取轨迹未记录：日志空间不足或目录不可写；动作不受影响。")

    def _write_header(self):
        header = HEADER.pack(
            MAGIC,
            1,
            RECORD_SIZE,
            self._max_records,
            self._started_ns,
            self.attempt_id.encode("ascii")[:16].ljust(16, b"\0"),
        )
        header = header.ljust(HEADER_SIZE, b"\0")
        self._mm[0:HEADER_SIZE] = header

    def _write_plan(self, plan):
        payload = {
            "schema": 1,
            "attempt_id": self.attempt_id,
            "run_id": self.session.run_id,
            "route": self.route,
            "time": _iso(self._started_ns),
            "plan": plan,
        }
        data = json.dumps(clean(payload), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(data) > PLAN_BYTES:
            payload = {
                "schema": 1,
                "attempt_id": self.attempt_id,
                "run_id": self.session.run_id,
                "route": self.route,
                "time": _iso(self._started_ns),
                "truncated": True,
                "plan_bytes": len(data),
            }
            self.plan_truncated = True
            data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        try:
            with open(self._plan_path, "r+b", buffering=0) as stream:
                stream.write(data)
                stream.truncate(len(data))
        except OSError:
            self.plan_truncated = True

    def set_plan(self, plan):
        if self.enabled:
            with self._lock:
                self._write_plan(plan)

    def _record_locked(self, kind, values=(), *, label="", side=None):
        if not self.enabled or self._finished:
            return
        if self._seq >= self._max_records:
            self.truncated = True
            return
        numbers = []
        for value in tuple(values)[:24]:
            try:
                number = float(value)
            except (TypeError, ValueError):
                number = math.nan
            numbers.append(number if math.isfinite(number) else math.nan)
        count = len(numbers)
        numbers.extend([math.nan] * (24 - count))
        wall_ns, mono_ns = _now()
        raw = RECORD.pack(
            RECORD_MAGIC,
            int(kind),
            SIDES.get(side, 0),
            count,
            self._seq,
            wall_ns,
            mono_ns,
            *numbers,
            _label(label),
        )
        try:
            self._mm[self._offset:self._offset + RECORD_SIZE] = raw
        except (ValueError, OSError):
            self.truncated = True
            return
        self._offset += RECORD_SIZE
        self._seq += 1

    def record(self, kind, values=(), *, label="", side=None):
        if not self.enabled:
            return
        try:
            with self._lock:
                self._record_locked(kind, values, label=label, side=side)
        except Exception:
            self.truncated = True

    def stage(self, name, *, side=None, **values):
        self.record(STAGE, values.values(), label=name, side=side)

    def note(self, name, *, side=None, **values):
        self.record(NOTE, values.values(), label=name, side=side)

    def arm_command(self, values, *, label="", side=None, pose=False):
        self.record(ARM_POSE_COMMAND if pose else ARM_JOINTS_COMMAND, values,
                    label=label, side=side)

    def hand_command(self, values, *, label="", side=None):
        self.record(HAND_COMMAND, values, label=label, side=side)

    def arm_feedback(self, values, *, label="", side=None, pose=False):
        self.record(ARM_POSE_FEEDBACK if pose else ARM_JOINTS_FEEDBACK, values,
                    label=label, side=side)

    def hand_feedback(self, values, *, label="", side=None):
        self.record(HAND_FEEDBACK, values, label=label, side=side)

    def _close_mapping(self):
        if self._mm is not None:
            try:
                self._mm.flush()
            except (OSError, ValueError):
                pass
            try:
                self._mm.close()
            except (OSError, ValueError):
                pass
            self._mm = None
        if self._stream is not None:
            try:
                self._stream.close()
            except OSError:
                pass
            self._stream = None

    def finish(self, outcome, **details):
        if not self.enabled:
            return
        with self._lock:
            if self._finished:
                return
            try:
                self._record_locked(NOTE, (), label="result")
            except Exception:
                pass
            self._finished = True
            self._close_mapping()
            used = HEADER_SIZE + self._seq * RECORD_SIZE
            try:
                with open(self._trace_path, "r+b", buffering=0) as stream:
                    stream.truncate(used)
            except OSError:
                pass
            finished_ns, _ = _now()
            result = {
                "schema": 1,
                "attempt_id": self.attempt_id,
                "run_id": self.session.run_id,
                "route": self.route,
                "outcome": str(outcome),
                "complete": not self.truncated and not self.plan_truncated,
                "truncated": self.truncated,
                "plan_truncated": self.plan_truncated,
                "records": self._seq,
                "started": _iso(self._started_ns),
                "finished": _iso(finished_ns),
                "details": details,
            }
            _write_reserved_json(self._result_path, result, RESULT_BYTES)
        try:
            self.session._attempt_finished(self)
        except Exception:
            pass


class DisabledAttempt:
    enabled = False

    def record(self, *_args, **_kwargs):
        pass

    stage = note = arm_command = hand_command = record
    arm_feedback = hand_feedback = record
    set_plan = finish = record


def _iso(value):
    return _iso_ns(value)


def _iso_ns(wall_ns):
    return datetime.fromtimestamp(wall_ns / 1e9, tz=timezone.utc).isoformat(timespec="milliseconds")
