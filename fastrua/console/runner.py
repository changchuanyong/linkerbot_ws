"""Episode lifecycle: spawn the eval script, claim its run dir, three-stage stop.

Stop path mirrors the LIBERO console Runner: process-group SIGINT (upstream
TerminalStop handles signals even without a tty), then SIGTERM, SIGKILL only
as an explicitly confirmed last resort (it skips finally: arm stays enabled,
no audit). Mode B env: services are managed separately, never killed here.
"""
from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path

# SIGKILL is POSIX-only; the runner executes on Spark (Linux), the numeric
# fallback keeps the module importable/testable on Windows dev machines.
SIG_INT = signal.SIGINT
SIG_TERM = signal.SIGTERM
SIG_KILL = getattr(signal, "SIGKILL", 9)


class EpisodeRunner:
    def __init__(self, workspace: Path, eval_script: Path, robot_config: Path,
                 results_roots, env_file: Path | None = None, log_dir: Path | None = None,
                 discover_fn=None):
        if discover_fn is None:
            from runs import discover as discover_fn  # fastrua/viewer on sys.path
        self.discover = discover_fn
        self.workspace = Path(workspace)
        self.eval_script = Path(eval_script)
        self.robot_config = Path(robot_config)
        self.results_roots = [Path(r) for r in results_roots]
        self.env_file = Path(env_file) if env_file else None
        self.log_dir = Path(log_dir) if log_dir else None
        self.proc = None
        self.started_at = None
        self.run_id = None
        self._known = set()
        self.exit_code = None
        self.stop_requested_at = None

    def active(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self, task: str, allow_motion: bool):
        if self.active():
            raise RuntimeError("an episode is already running")
        self._known = {r["id"] for r in self.discover(self.results_roots)}
        env = dict(os.environ)
        env.update({
            "ALLOW_MOTION": "1" if allow_motion else "0",
            "TASK": task,
            "ROBOT_CONFIG": str(self.robot_config),
            "API_BASE": "http://127.0.0.1:48710/v1",
            "SAM3_URL": "http://127.0.0.1:18300",
            "ROS_DOMAIN_ID": os.environ.get("ROS_DOMAIN_ID", "117"),
        })
        if self.env_file:
            env["RUA_HARNESS_ENV"] = str(self.env_file)
        log = subprocess.DEVNULL
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            log = open(self.log_dir / "episode.log", "ab")
        self.proc = subprocess.Popen(
            ["bash", str(self.eval_script)], env=env, cwd=str(self.workspace),
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True)
        self.started_at = time.time()
        self.run_id = None
        self.exit_code = None
        self.stop_requested_at = None
        return {"pid": self.proc.pid}

    def poll(self):
        if self.proc is None:
            return
        code = self.proc.poll()
        if code is not None:
            self.exit_code = code
        if self.run_id is None:
            for entry in self.discover(self.results_roots):
                if entry["id"] not in self._known:
                    self.run_id = entry["id"]
                    break

    def status(self):
        self.poll()
        return {
            "active": self.active(),
            "pid": self.proc.pid if self.proc else None,
            "run_id": self.run_id,
            "exit_code": self.exit_code,
            "seconds": round(time.time() - self.started_at, 1) if self.started_at else None,
            "stop_requested_at": self.stop_requested_at,
        }

    def stop(self, force=False, int_wait=15.0, term_wait=5.0):
        if not self.active():
            return {"stopped": True, "already": True}
        self.stop_requested_at = time.time()
        pgid = os.getpgid(self.proc.pid)
        os.killpg(pgid, SIG_INT)
        # the eval script re-execs through a sourcing bash; a SIGINT landing in
        # that window can be swallowed (bash discards it when the child handles
        # SIGINT). A second INT one second later reaches the python handler.
        time.sleep(1.0)
        if self.active():
            os.killpg(pgid, SIG_INT)
        if self._wait(int_wait):
            return {"stopped": True, "signal": "SIGINT"}
        os.killpg(pgid, SIG_TERM)
        if self._wait(term_wait):
            return {"stopped": True, "signal": "SIGTERM"}
        if force:
            os.killpg(pgid, SIG_KILL)
            self._wait(3.0)
            return {"stopped": True, "signal": "SIGKILL"}
        return {"stopped": False, "signal": "SIGTERM",
                "note": "still alive; force=true (confirmed) required for SIGKILL"}

    def _wait(self, seconds):
        deadline = time.time() + seconds
        while time.time() < deadline:
            if self.proc.poll() is not None:
                self.exit_code = self.proc.returncode
                return True
            time.sleep(0.3)
        return self.proc.poll() is not None