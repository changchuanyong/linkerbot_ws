"""Offline tests for the real-robot console: gates, interlock, caps, stop sequence."""
import json
import signal
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

CONSOLE = Path(__file__).resolve().parents[1] / "console"
VIEWER = Path(__file__).resolve().parents[1] / "viewer"
HARNESS_SRC = Path(__file__).resolve().parents[1] / "harness" / "src"
for p in (CONSOLE, VIEWER, HARNESS_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import interlock as il_mod  # noqa: E402
import manual as manual_mod  # noqa: E402
import runner as runner_mod  # noqa: E402
import services as svc_mod  # noqa: E402

# load by path: the viewer also owns a top-level module named "server"
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("console_server", CONSOLE / "server.py")
console_server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(console_server)
Handler = console_server.Handler

CONFIG_OK = {"calibration_review": {"status": "validated"},
             "table_guard": {"enabled": True, "table_z_m": 0.0, "clearance_m": 0.005,
                             "tool_radius_m": 0.09},
             "workspace_box": {"x": [0.2, 0.65], "y": [-0.1, 0.55], "z": [0.02, 0.6]}}
CONFIG_PENDING = {**CONFIG_OK, "calibration_review": {"status": "pending_revalidation"}}


class StubRobotUi(BaseHTTPRequestHandler):
    state = {"devices": {"left_arm": {"connected": True, "pose": [0.4, 0.2, 0.3, 0, 0, 0]},
                         "left_hand": {"connected": True}}}
    calls = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        body = json.dumps(self.state).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        StubRobotUi.calls.append(self.path)
        if self.path.endswith("/disconnect"):
            key = self.path.split("/")[3]
            self.state["devices"][key]["connected"] = False
        body = b"{}"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def stub_ui():
    StubRobotUi.calls = []
    StubRobotUi.state = {"devices": {
        "left_arm": {"connected": True, "pose": [0.4, 0.2, 0.3, 0, 0, 0]},
        "left_hand": {"connected": True}}}
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), StubRobotUi)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


class FakeRunner:
    def __init__(self, active=False):
        self._active = active
        self.stops = []

    def active(self):
        return self._active

    def stop(self, force=False):
        self.stops.append(force)
        self._active = False
        return {"stopped": True}

    def status(self):
        return {"active": self._active}


def test_operator_and_calibration_gates(stub_ui):
    il = il_mod.Interlock(lambda: CONFIG_PENDING, stub_ui)
    with pytest.raises(il_mod.GateError) as e:
        il.require_operator(None)
    assert e.value.code == 403
    token = il.set_operator(True)
    il.require_operator(token)
    with pytest.raises(il_mod.GateError) as e:
        il.require_operator("wrong")
    assert e.value.code == 403
    with pytest.raises(il_mod.GateError) as e:
        il.require_calibrated()
    assert e.value.code == 403
    il2 = il_mod.Interlock(lambda: CONFIG_OK, stub_ui)
    il2.require_calibrated()


def test_estop_latch_and_release(stub_ui):
    il = il_mod.Interlock(lambda: CONFIG_OK, stub_ui)
    runner = FakeRunner(active=True)
    result = il.estop(runner)
    assert result["estopped"] is True and runner.stops == [False]
    assert "/api/devices/left_arm/stop" in StubRobotUi.calls
    token = il.set_operator(True)
    with pytest.raises(il_mod.GateError) as e:
        il.motion_gates(token)
    assert e.value.code == 409
    with pytest.raises(il_mod.GateError) as e:
        il.release(False)
    assert e.value.code == 400
    il.release(True)
    il.motion_gates(token)


def test_episode_preflight_can_interlock(stub_ui):
    il = il_mod.Interlock(lambda: CONFIG_OK, stub_ui)
    runner = FakeRunner()
    with pytest.raises(il_mod.GateError) as e:
        il.episode_preflight(runner, disconnect_confirm=False)
    assert e.value.code == 409
    il.episode_preflight(runner, disconnect_confirm=True)
    assert "/api/devices/left_arm/disconnect" in StubRobotUi.calls
    assert "/api/devices/left_hand/disconnect" in StubRobotUi.calls
    assert il_mod.left_connected(il_mod.robot_ui_state(stub_ui)) is False
    il.episode_preflight(runner)  # now free
    runner._active = True
    with pytest.raises(il_mod.GateError) as e:
        il.require_no_episode(runner)
    assert e.value.code == 409


def test_manual_caps_and_guard():
    dev = {"pose": [0.4, 0.2, 0.3, 0, 0, 0]}
    manual_mod.validate("left_arm", "angle-step", {"index": 0, "delta": 0.05}, dev, CONFIG_OK)
    with pytest.raises(manual_mod.ManualGate):
        manual_mod.validate("left_arm", "angle-step", {"index": 0, "delta": 0.2}, dev, CONFIG_OK)
    with pytest.raises(manual_mod.ManualGate):
        manual_mod.validate("left_arm", "pose-step", {"index": 0, "delta": 0.05}, dev, CONFIG_OK)
    with pytest.raises(manual_mod.ManualGate):
        manual_mod.validate("left_arm", "speed", {"ratio": 50}, dev, CONFIG_OK)
    with pytest.raises(manual_mod.ManualGate):
        manual_mod.validate("left_arm", "fly", {}, dev, CONFIG_OK)
    from rua_harness.real.linkerbot_a7.table_guard import GuardRefused
    with pytest.raises(GuardRefused):
        manual_mod.validate("left_arm", "pose-step", {"index": 2, "delta": -0.03},
                            {"pose": [0.4, 0.2, 0.11, 0, 0, 0]}, CONFIG_OK)
    manual_mod.validate("left_arm", "pose-step", {"index": 0, "delta": 0.02}, dev, CONFIG_OK)


def test_runner_stop_sequence(monkeypatch):
    signals = []

    class Proc:
        pid = 4321
        returncode = None
        exited = False

        def poll(self):
            return 0 if self.exited else None

    holder = {"procs": [], "exit_on_int": True}

    def popen(*a, **k):
        p = Proc()
        holder["procs"].append(p)
        return p

    monkeypatch.setattr(runner_mod.subprocess, "Popen", popen)
    # POSIX-only APIs (runner runs on Spark); stubs for Windows dev machines
    monkeypatch.setattr(runner_mod.os, "getpgid", lambda pid: pid, raising=False)

    def killpg(pgid, sig):
        signals.append(sig)
        if sig == runner_mod.SIG_INT and holder["exit_on_int"]:
            holder["procs"][-1].exited = True

    monkeypatch.setattr(runner_mod.os, "killpg", killpg, raising=False)
    r = runner_mod.EpisodeRunner(Path("/ws"), Path("/ws/e.sh"), Path("/ws/c.json"), [],
                                 discover_fn=lambda roots: [])
    r.start("task", False)
    assert r.stop() == {"stopped": True, "signal": "SIGINT"}
    assert signals == [runner_mod.SIG_INT]

    signals.clear()
    holder["exit_on_int"] = False
    r.start("task", False)
    result = r.stop(force=True, int_wait=0.2, term_wait=0.2)
    assert signals == [runner_mod.SIG_INT, runner_mod.SIG_INT,
                       runner_mod.SIG_TERM, runner_mod.SIG_KILL]
    assert result["signal"] == "SIGKILL"


def test_services_three_state(monkeypatch):
    svc = svc_mod.Service("x", probe="http://probe", pgrep="pat", start_argv=["true"])
    monkeypatch.setattr(svc_mod, "_probe", lambda url, timeout=1.5: True)
    monkeypatch.setattr(svc_mod, "_pgrep", lambda pat: [])
    assert svc.state() == "ok"
    monkeypatch.setattr(svc_mod, "_probe", lambda url, timeout=1.5: False)
    monkeypatch.setattr(svc_mod, "_pgrep", lambda pat: [123])
    assert svc.state() == "starting"
    monkeypatch.setattr(svc_mod, "_pgrep", lambda pat: [])
    assert svc.state() == "stopped"
    with pytest.raises(svc_mod.Conflict):
        monkeypatch.setattr(svc_mod, "_probe", lambda url, timeout=1.5: True)
        svc.start()


@pytest.fixture
def http_console(stub_ui):
    il = il_mod.Interlock(lambda: CONFIG_OK, stub_ui)
    console = SimpleNamespace(interlock=il, runner=FakeRunner(), robot_config=lambda: CONFIG_OK,
                              audit=lambda *a, **k: None, services={}, registry=None,
                              robot_ui_base=stub_ui)
    Handler.console = console
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", il
    httpd.shutdown()
    httpd.server_close()


def _req(base, method, path, body=None, token=None):
    import urllib.error
    import urllib.request
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-Operator-Token"] = token
    req = urllib.request.Request(base + path, method=method,
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_http_gates_and_manual_proxy(http_console):
    base, il = http_console
    code, _ = _req(base, "POST", "/api/manual/left_arm/enable", {})
    assert code == 403  # no operator token
    token = il.set_operator(True)
    code, body = _req(base, "POST", "/api/manual/left_arm/enable", {}, token)
    assert code == 200  # proxied to stub robot_ui
    code, _ = _req(base, "POST", "/api/episode/stop", {"force": True}, token)
    assert code == 400  # SIGKILL needs confirm
    il.estopped = True
    code, _ = _req(base, "POST", "/api/manual/left_arm/enable", {}, token)
    assert code == 409
    code, _ = _req(base, "POST", "/api/episode", {"allow_motion": False}, token)
    assert code == 409
    code, _ = _req(base, "POST", "/api/estop/release", {}, token)
    assert code == 400
    il.estopped = False
    code, body = _req(base, "POST", "/api/operator", {"present": True})
    assert code == 200 and body["token"]
    code, _ = _req(base, "POST", "/api/manual/left_arm/pose-step",
                   {"index": 2, "delta": -0.3}, body["token"])
    assert code == 400  # guard/step cap