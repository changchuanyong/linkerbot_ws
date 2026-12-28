"""Run discovery and incremental record parsing for the read-only viewer.

Records are written by rua_harness.runtime.records.Records: cells/events/states
jsonl are append-only and flushed per line; transcript.json/result.json appear
only when the episode seals. Parsing caches by (mtime, size) and reads jsonl
incrementally from a byte offset, so polling a running episode is cheap.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

RUN_MARKERS = ("cells.jsonl", "result.json", "prompt.md")
JSONL_FILES = ("cells.jsonl", "events.jsonl", "states.jsonl")
RUNNING_WINDOW_S = 30.0


def discover(roots) -> list[dict]:
    """One entry per run directory under the given roots (id = directory name)."""
    runs = {}
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            if not child.is_dir():
                continue
            if not any((child / marker).exists() for marker in RUN_MARKERS):
                continue
            run_id = child.name
            if run_id in runs:
                run_id = f"{root.name}-{child.name}"
            runs[run_id] = {"id": run_id, "dir": child, "root": root}
    return list(runs.values())


def _stat(path: Path):
    try:
        st = path.stat()
        return (st.st_mtime, st.st_size)
    except OSError:
        return None


def status(run_dir: Path, now=None) -> str:
    if (run_dir / "result.json").exists():
        return "sealed"
    now = time.time() if now is None else now
    for name in JSONL_FILES:
        stat = _stat(run_dir / name)
        if stat and now - stat[0] < RUNNING_WINDOW_S:
            return "running"
    return "stale"


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


class JsonlTail:
    """Incremental line reader with (mtime, size) caching and byte offsets."""

    def __init__(self, path: Path):
        self.path = path
        self._stat = None
        self._offset = 0
        self._lines: list[dict] = []

    def _refresh(self):
        stat = _stat(self.path)
        if stat == self._stat:
            return
        if stat is None:
            self._stat, self._offset, self._lines = None, 0, []
            return
        mtime, size = stat
        if self._stat is not None and size < self._offset:
            self._offset, self._lines = 0, []  # truncated/replaced: reread
        with open(self.path, "r", encoding="utf-8") as f:
            f.seek(self._offset)
            chunk = f.read()
            self._offset = f.tell()
        for line in chunk.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                self._lines.append(json.loads(line))
            except ValueError:
                continue
        self._stat = stat

    def lines(self, after=0) -> list[dict]:
        self._refresh()
        return self._lines[after:]

    def count(self) -> int:
        self._refresh()
        return len(self._lines)


class Run:
    def __init__(self, run_id: str, run_dir: Path):
        self.id = run_id
        self.dir = run_dir
        self._tails = {name: JsonlTail(run_dir / name) for name in JSONL_FILES}
        self._result_stat = None
        self._result = None

    def result(self):
        stat = _stat(self.dir / "result.json")
        if stat != self._result_stat:
            self._result_stat = stat
            self._result = read_json(self.dir / "result.json") if stat else None
        return self._result

    def summary(self) -> dict:
        result = self.result()
        cells = self._tails["cells.jsonl"]
        events = self._tails["events.jsonl"]
        last_cell = cells.lines()[-1] if cells.count() else {}
        reply_turns = sum(1 for e in events.lines() if e.get("kind") == "reply")
        errors = sum(1 for e in events.lines() if e.get("kind") == "error")
        errors += sum(1 for c in cells.lines() if c.get("error"))
        if result:
            errors += len(result.get("errors") or [])
        return {
            "id": self.id,
            "status": status(self.dir),
            "task": (result or {}).get("task") or self._task_from_prompt(),
            "bench": (result or {}).get("bench"),
            "end": (result or {}).get("end"),
            "success": (result or {}).get("success"),
            "step": (result or {}).get("step", last_cell.get("step_after")),
            "step_limit": (result or {}).get("step_limit"),
            "cells": cells.count(),
            "turns": (result or {}).get("turns", reply_turns),
            "seconds": (result or {}).get("seconds"),
            "errors": errors,
        }

    def _task_from_prompt(self) -> str:
        try:
            text = (self.dir / "prompt.md").read_text(encoding="utf-8")
        except OSError:
            return self.id
        for line in text.splitlines():
            if line.startswith("Instruction (authoritative):"):
                return line.split(":", 1)[1].strip().strip("'\"")
        for line in text.splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                return line
        return self.id

    def detail(self) -> dict:
        result = self.result()
        prompt = None
        try:
            prompt = (self.dir / "prompt.md").read_text(encoding="utf-8")
        except OSError:
            pass
        return {
            "id": self.id,
            "status": status(self.dir),
            "result": result,
            "card": (result or {}).get("card"),
            "settings": (result or {}).get("settings"),
            "prompt": prompt,
            "counts": {name: self._tails[name].count() for name in JSONL_FILES},
        }

    def cells(self, after=0) -> list[dict]:
        return self._tails["cells.jsonl"].lines(after)

    def events(self, after=0) -> list[dict]:
        return self._tails["events.jsonl"].lines(after)

    def states(self, after=0) -> list[dict]:
        return self._tails["states.jsonl"].lines(after)

    def pictures(self) -> list[dict]:
        out = []
        pic_dir = self.dir / "pictures"
        if pic_dir.is_dir():
            for path in sorted(pic_dir.iterdir()):
                if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                    continue
                stem = path.stem
                number, _, kind = stem.partition("_")
                out.append({"number": int(number) if number.isdigit() else None,
                            "kind": kind, "file": f"pictures/{path.name}"})
        return out

    def frames(self) -> list[str]:
        frame_dir = self.dir / "frames"
        if not frame_dir.is_dir():
            return []
        return [f"frames/{p.name}" for p in sorted(frame_dir.iterdir())
                if p.suffix.lower() in (".jpg", ".jpeg", ".png")]

    def safe_file(self, rel: str) -> Path | None:
        """Resolve a relative path strictly inside the run directory."""
        if not rel or rel.startswith(("/", "\\")) or ":" in rel.split("/")[0]:
            return None
        candidate = (self.dir / rel).resolve()
        try:
            candidate.relative_to(self.dir.resolve())
        except ValueError:
            return None
        return candidate if candidate.is_file() else None


class Registry:
    def __init__(self, roots):
        self.roots = [Path(r) for r in roots]
        self._runs: dict[str, Run] = {}
        self._scan_stat = None
        self._scan_at = 0.0

    def _rescan(self, force=False):
        now = time.time()
        stats = tuple(_stat(root) for root in self.roots)
        if not force and stats == self._scan_stat and now - self._scan_at < 5.0:
            return
        self._scan_stat = stats
        self._scan_at = now
        found = discover(self.roots)
        keep = {}
        for entry in found:
            run = self._runs.get(entry["id"])
            if run is None or run.dir != entry["dir"]:
                run = Run(entry["id"], entry["dir"])
            keep[entry["id"]] = run
        self._runs = keep

    def runs(self) -> list[Run]:
        self._rescan()
        return list(self._runs.values())

    def get(self, run_id: str) -> Run | None:
        self._rescan()
        return self._runs.get(run_id)