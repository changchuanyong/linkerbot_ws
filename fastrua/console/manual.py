"""Gated proxy to robot_ui's manual control API (no robot code of our own).

robot_ui already implements joint/Cartesian stepping with SDK IK protection;
the console adds the workspace-level rails on top: table floor + workspace box
on Cartesian targets, per-step delta caps, joint-speed ratio cap. robot_ui is
never modified; while an episode runs its devices are disconnected and it
refuses motion itself (_require_connected).
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request

from rua_harness.real.linkerbot_a7.table_guard import GuardRefused, TableGuard

DEVICE_ACTIONS = {"connect", "disconnect", "enable", "disable", "stop", "home",
                  "speed", "angles", "angle-step", "pose", "pose-step"}
MAX_STEP_M = 0.03
MAX_STEP_RAD = 0.1
MAX_SPEED_RATIO = 30.0  # robot_ui speed_ratio is percent of joint speed


class ManualGate(RuntimeError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def validate(device, action, payload, robot_ui_device_state, config):
    if action not in DEVICE_ACTIONS:
        raise ManualGate(404, f"unknown manual action {action!r}")
    if action == "angle-step":
        if abs(float(payload.get("delta", 0))) > MAX_STEP_RAD:
            raise ManualGate(400, f"angle-step |delta| cap {MAX_STEP_RAD} rad")
    elif action == "pose-step":
        index = int(payload.get("index", -1))
        delta = float(payload.get("delta", 0))
        if not 0 <= index <= 5:
            raise ManualGate(400, "pose-step index must be 0..5")
        cap = MAX_STEP_M if index < 3 else MAX_STEP_RAD
        if abs(delta) > cap:
            raise ManualGate(400, f"pose-step |delta| cap {cap} for index {index}")
        if index < 3:
            pose = (robot_ui_device_state or {}).get("pose") or [0.0] * 6
            target = list(pose[:3])
            target[index] += delta
            _guard(config).check_point(target, label="pose-step target")
    elif action == "pose":
        pose = payload.get("pose") or []
        if len(pose) != 6:
            raise ManualGate(400, "pose needs six values")
        _guard(config).check_point(pose[:3], label="pose target")
    elif action == "speed":
        ratio = float(payload.get("ratio", 0))
        if not 0 < ratio <= MAX_SPEED_RATIO:
            raise ManualGate(400, f"speed ratio cap {MAX_SPEED_RATIO}% during bring-up")
    return True


def _guard(config):
    return TableGuard(config or {})


def proxy(base, device, action, payload):
    url = base.rstrip("/") + f"/api/devices/{device}/{action}"
    req = urllib.request.Request(url, data=json.dumps(payload or {}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read())
        except Exception:
            body = {"detail": str(exc)}
        return exc.code, body


def hand_preset(base, device, preset):
    url = base.rstrip("/") + f"/api/hands/{device}/preset/{preset}"
    req = urllib.request.Request(url, data=b"{}", headers={"Content-Type": "application/json"},
                                 method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read())
        except Exception:
            body = {"detail": str(exc)}
        return exc.code, body