"""Online cuRobo planning client for the fixed-station hardware path.

The GPU worker runs in a separate venv (cuRobo/PyTorch are not installed in
the arm SDK venv). Any failure here is expected to trigger the caller's SDK
fallback, never to abort a grasp on its own.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading

WORKER_MODULE = "curobo_offline.online_worker"
DEFAULT_GPU_PYTHON = Path.home() / "curobo-venv" / "bin" / "python"


class CuroboUnavailable(RuntimeError):
    """GPU venv or worker cannot run on this machine."""


class CuroboPlanError(RuntimeError):
    """Worker started but planning, validation or communication failed."""


def resolve_gpu_python(explicit=None) -> Path:
    candidate = explicit or os.environ.get("LINKERBOT_CUROBO_PY") or DEFAULT_GPU_PYTHON
    path = Path(candidate).expanduser()
    if not path.is_file():
        raise CuroboUnavailable(f"cuRobo GPU python not found: {path}")
    return path


class CuroboOnlineClient:
    def __init__(self, *, side: str, tcp_offset_m, repo_root=None, python=None,
                 startup_timeout: float = 120.0, request_timeout: float = 30.0):
        self.python = resolve_gpu_python(python)
        self.side = side
        self.tcp = tuple(float(v) for v in tcp_offset_m)
        self.repo_root = Path(repo_root).resolve() if repo_root else Path(__file__).resolve().parents[1]
        self.startup_timeout = float(startup_timeout)
        self.request_timeout = float(request_timeout)
        self._child = None
        self._lines = None
        self._reader = None
        self.warmup_time_s = None

    def _pump(self):
        for line in self._child.stdout:
            self._lines.put(line)
        self._lines.put(None)

    def _ensure_started(self):
        if self._child is not None:
            return
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [str(self.repo_root / "tools"), str(self.repo_root), env.get("PYTHONPATH", "")]
        )
        self._child = subprocess.Popen(
            [str(self.python), "-m", WORKER_MODULE],
            cwd=str(self.repo_root), env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8",
        )
        self._lines = queue.Queue()
        self._reader = threading.Thread(target=self._pump, daemon=True)
        self._reader.start()
        config = {"side": self.side, "tcp_offset_m": self.tcp, "repo_root": str(self.repo_root)}
        self._send(config)
        answer = self._read(self.startup_timeout)
        if not answer.get("ok"):
            self.close()
            raise CuroboUnavailable(f"cuRobo worker startup failed: {answer.get('error')}")
        self.warmup_time_s = answer.get("warmup_time_s")

    def _send(self, payload):
        try:
            self._child.stdin.write(json.dumps(payload, allow_nan=False) + "\n")
            self._child.stdin.flush()
        except (OSError, ValueError) as exc:
            raise CuroboPlanError(f"cuRobo worker write failed: {exc}") from exc

    def _read(self, timeout):
        try:
            line = self._lines.get(timeout=timeout)
        except queue.Empty:
            raise CuroboPlanError(f"cuRobo worker timed out after {timeout:.0f}s") from None
        if line is None:
            raise CuroboPlanError("cuRobo worker exited before responding")
        try:
            return json.loads(line)
        except json.JSONDecodeError as exc:
            raise CuroboPlanError(f"cuRobo worker protocol error: {exc}") from exc

    def plan(self, start_joints, segments, max_joint_step_rad: float = 0.25) -> dict:
        self._ensure_started()
        self._send({
            "op": "plan",
            "start_joints": [float(v) for v in start_joints],
            "segments": [
                {"name": name, "target_pose_zyx": [float(v) for v in pose]}
                for name, pose in segments
            ],
            "max_joint_step_rad": float(max_joint_step_rad),
        })
        answer = self._read(self.request_timeout)
        if not answer.get("ok"):
            raise CuroboPlanError(f"cuRobo planning failed: {answer.get('error')}")
        return answer["segments"]

    def ping(self) -> bool:
        self._ensure_started()
        self._send({"op": "ping"})
        return bool(self._read(self.request_timeout).get("ok"))

    def close(self):
        child, self._child = self._child, None
        if child is None:
            return
        try:
            child.stdin.close()
        except OSError:
            pass
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
        finally:
            child.stdout.close()