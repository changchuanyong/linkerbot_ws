"""Service registry: probe + pgrep three-state, spawn/stop process groups.

Pattern borrowed from the LIBERO console (fast-rua-console backend/app.py):
probe URL for health, pgrep for liveness, start_new_session spawns, stop via
custom command then process-group SIGTERM -> SIGKILL. Commands match
fastrua/examples/eval/eval_linkerbot_a7.sh (Triton attention on Spark).
"""
from __future__ import annotations

import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path


def _probe(url, timeout=1.5):
    if not url:
        return False
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def _pgrep(pattern):
    try:
        out = subprocess.check_output(["pgrep", "-f", pattern], text=True)
    except subprocess.CalledProcessError:
        return []
    own = {os.getpid()}
    try:
        own.add(os.getpgid(0))
    except OSError:
        pass
    pids = []
    for line in out.split():
        try:
            pid = int(line)
        except ValueError:
            continue
        if pid in own:
            continue
        try:
            if os.getpgid(pid) == os.getpgid(0):
                continue
        except OSError:
            continue
        pids.append(pid)
    return pids


class Service:
    def __init__(self, name, *, probe=None, pgrep, start_argv, start_env=None,
                 cwd=None, stop_cmd=None, core=False, log_dir=None):
        self.name = name
        self.probe_url = probe
        self.pgrep = pgrep
        self.start_argv = start_argv
        self.start_env = start_env or {}
        self.cwd = cwd
        self.stop_cmd = stop_cmd
        self.core = core
        self.log_dir = Path(log_dir) if log_dir else None
        self.pid = None
        self.started_at = None

    def state(self):
        if self.probe_url is None:
            # no HTTP probe (e.g. camera driver): process liveness is health
            return "ok" if _pgrep(self.pgrep) else "stopped"
        if _probe(self.probe_url):
            return "ok"
        if _pgrep(self.pgrep):
            return "starting"
        return "stopped"

    def start(self):
        if self.state() == "ok":
            raise Conflict(f"{self.name} already healthy")
        env = dict(os.environ, **self.start_env)
        log = subprocess.DEVNULL
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            log = open(self.log_dir / f"{self.name}.log", "ab")
        proc = subprocess.Popen(self.start_argv, env=env, cwd=self.cwd,
                                stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
        self.pid = proc.pid
        self.started_at = time.time()
        return {"pid": proc.pid}

    def stop(self, term_wait=15.0):
        if self.stop_cmd:
            subprocess.run(self.stop_cmd, capture_output=True, timeout=30)
        pids = _pgrep(self.pgrep)
        if not pids:
            self.pid = None
            return {"stopped": True}
        for pid in pids:
            try:
                os.killpg(os.getpgid(pid), signal.SIGTERM)
            except OSError:
                pass
        deadline = time.time() + term_wait
        while time.time() < deadline and _pgrep(self.pgrep):
            time.sleep(0.5)
        for pid in _pgrep(self.pgrep):
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except OSError:
                pass
        self.pid = None
        return {"stopped": True}


class Conflict(RuntimeError):
    pass


def build_services(workspace: Path, *, serve_python=None, sam3_checkpoint=None,
                   robot_ui_dir=None, log_dir=None):
    workspace = Path(workspace)
    fastrua = workspace / "third_party" / "Fast-RUA"
    serve_python = serve_python or str(workspace / ".venvs/fastrua-serve/bin/python")
    sam3_checkpoint = sam3_checkpoint or str(workspace / "checkpoints/sam3/sam3.pt")
    robot_ui_dir = Path(robot_ui_dir or Path.home() / "linker_a7o6_python_sdk")
    ros_script = (
        'source /opt/ros/jazzy/setup.bash && '
        f'source {workspace}/vision/foundationpose/install/local_setup.bash && '
        'export ROS_DOMAIN_ID=117 && exec ros2 launch orbbec_camera '
        'gemini_330_series.launch.py camera_name:=gemini serial_number:=CP2166Y00090 '
        'color_width:=848 color_height:=480 color_fps:=30 depth_width:=848 depth_height:=480 '
        'depth_fps:=30 depth_registration:=true align_mode:=SW enable_frame_sync:=true '
        'frame_aggregate_mode:=full_frame enable_depth_scale:=true enable_point_cloud:=false '
        'publish_tf:=false trigger_out_enabled:=false'
    )
    return {
        "vllm": Service(
            "vllm", probe="http://127.0.0.1:18080/v1/models",
            pgrep="vllm.entrypoints.cli.main serve", core=True, log_dir=log_dir,
            start_argv=["bash", str(fastrua / "serving/serve_vllm.sh"),
                        "--attention-backend", "TRITON_ATTN"],
            start_env={"MODEL_PATH": str(workspace / "checkpoints/Fast-RUA-9B-SFT"),
                       "SERVED_NAME": "fast-rua-9b-sft", "PORT": "18080",
                       "SPEC_METHOD": "none", "GPU_MEM_UTIL": "0.8",
                       "TEMPERATURE": "0.35", "TOP_P": "0.9",
                       "PYTHON_BIN": serve_python, "CUDA_VISIBLE_DEVICES": "0"},
            cwd=str(fastrua)),
        "gateway": Service(
            "gateway", probe="http://127.0.0.1:48710/health",
            pgrep="local_gateway.py", core=True, log_dir=log_dir,
            start_argv=[serve_python, str(fastrua / "serving/local_gateway.py"),
                        "--model", "fast-rua-9b-sft", "--temperature", "0.35",
                        "--top-p", "0.9", "--records-dir", str(workspace / "runs/gateway_records")],
            cwd=str(fastrua)),
        "sam3": Service(
            "sam3", probe="http://127.0.0.1:18300/health",
            pgrep="sam3_server.py", core=True, log_dir=log_dir,
            start_argv=["bash", str(fastrua / "harness/scripts/sam3_service.sh"),
                        "start", "0", "18300"],
            start_env={"SAM3_PYTHON": serve_python, "SAM3_CHECKPOINT_PATH": sam3_checkpoint},
            stop_cmd=["bash", str(fastrua / "harness/scripts/sam3_service.sh"), "stop", "18300"],
            cwd=str(fastrua)),
        "camera_driver": Service(
            "camera_driver", pgrep="camera_name:=gemini ", log_dir=log_dir,
            start_argv=["bash", "-c", ros_script]),
        "robot_ui": Service(
            "robot_ui", probe="http://127.0.0.1:8000/api/state",
            pgrep="robot_ui.backend.main:app", log_dir=log_dir,
            # the stack owns camera_driver; robot_ui must not open a second
            # driver on the same USB device
            start_env={"ROBOT_UI_START_ORBBEC": "0"},
            start_argv=["bash", "-c", f"cd {robot_ui_dir} && exec ./robot_ui/start.sh real"]),
    }