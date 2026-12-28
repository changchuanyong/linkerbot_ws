"""Locate the linkerbot workspace and bootstrap its tools/ modules.

The adapter runs from third_party/Fast-RUA/harness/src/rua_harness/real/
linkerbot_a7/ on Spark, but its source lives under fastrua/ in the workspace;
both layouts sit at different depths, so the root is found by walking up to
the directory that owns tools/workspace_sdk.py (or an explicit override).
"""
from __future__ import annotations

import os
import sys
import warnings
from contextlib import contextmanager
from pathlib import Path

_MARKER = Path("tools") / "workspace_sdk.py"


def find_workspace_root(explicit=None) -> Path:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    env = os.environ.get("LINKERBOT_WS_ROOT")
    if env:
        candidates.append(Path(env))
    here = Path(__file__).resolve()
    candidates.extend(here.parents)
    for candidate in candidates:
        if (candidate / _MARKER).is_file():
            return candidate
    raise FileNotFoundError(
        "linkerbot workspace root not found; set LINKERBOT_WS_ROOT or pass "
        "workspace_root in the robot config (expected tools/workspace_sdk.py)"
    )


def ensure_tools(root: Path) -> Path:
    tools = str(root / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    return root / "tools"


@contextmanager
def process_lock(path):
    """Single-holder lock; fcntl on Linux (Spark), best-effort elsewhere."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+", encoding="utf-8")
    try:
        try:
            import fcntl
        except ImportError:
            fcntl = None
        if fcntl is not None:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(
                    f"another process holds {path}; one CAN controller at a time"
                ) from exc
        else:
            try:
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except (ImportError, OSError):
                warnings.warn(
                    f"no file locking on this platform; {path} is advisory only",
                    RuntimeWarning,
                    stacklevel=2,
                )
        yield handle
    finally:
        handle.close()