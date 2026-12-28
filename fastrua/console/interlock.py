"""Safety interlock: operator token, calibration gate, CAN ownership, E-STOP.

CAN is single-holder: robot_ui owns it while its left devices are connected;
the episode controller owns it while an episode runs. The console owns the
handoff: episode start requires robot_ui left devices disconnected (optionally
performed by the console after explicit confirmation); manual jog is refused
while an episode is active (robot_ui itself also refuses via _require_connected).
"""
from __future__ import annotations

import json
import secrets
import time
import urllib.request


class GateError(RuntimeError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def robot_ui_state(base, timeout=2.0):
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(base.rstrip("/") + "/api/state", timeout=timeout) as r:
            return json.loads(r.read())
    except Exception:
        return None


def robot_ui_post(base, path, timeout=10.0):
    req = urllib.request.Request(base.rstrip("/") + path, data=b"{}",
                                 headers={"Content-Type": "application/json"}, method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as r:
        return json.loads(r.read())


def left_connected(state):
    if not state:
        return False
    devices = state.get("devices") or {}
    return any((devices.get(k) or {}).get("connected") for k in ("left_arm", "left_hand"))


class Interlock:
    def __init__(self, robot_config_getter, robot_ui_base):
        self.robot_config_getter = robot_config_getter
        self.robot_ui_base = robot_ui_base
        self.token = None
        self.estopped = False
        self.estopped_at = None

    # -- operator ----------------------------------------------------------
    def set_operator(self, present: bool):
        if present:
            self.token = secrets.token_hex(8)
        else:
            self.token = None
        return self.token

    def require_operator(self, token):
        if not self.token or token != self.token:
            raise GateError(403, "operator presence not confirmed on this console session")

    def require_calibrated(self):
        config = self.robot_config_getter() or {}
        status = (config.get("calibration_review") or {}).get("status")
        if status != "validated":
            raise GateError(403, f"calibration_review.status={status!r}; Stage A sign-off required")

    def require_not_estopped(self):
        if self.estopped:
            raise GateError(409, "console is E-STOP latched; release explicitly first")

    def motion_gates(self, token):
        self.require_not_estopped()
        self.require_operator(token)
        self.require_calibrated()

    # -- interlock ---------------------------------------------------------
    def require_no_episode(self, runner):
        if runner.active():
            raise GateError(409, "an episode is running; manual control is locked out")

    def episode_preflight(self, runner, disconnect_confirm=False):
        self.require_no_episode(runner)
        state = robot_ui_state(self.robot_ui_base)
        if left_connected(state):
            if not disconnect_confirm:
                raise GateError(409, "robot_ui left devices hold CAN; pass disconnect_confirm=true "
                                     "to let the console disconnect them (arm keeps holding)")
            for key in ("left_arm", "left_hand"):
                if ((state.get("devices") or {}).get(key) or {}).get("connected"):
                    robot_ui_post(self.robot_ui_base, f"/api/devices/{key}/disconnect")

    # -- e-stop ------------------------------------------------------------
    def estop(self, runner):
        errors = []
        state = robot_ui_state(self.robot_ui_base) or {}
        for key in ("left_arm", "left_hand"):
            if not ((state.get("devices") or {}).get(key) or {}).get("connected"):
                continue  # nothing held; robot_ui refuses stop on unconnected devices
            try:
                robot_ui_post(self.robot_ui_base, f"/api/devices/{key}/stop", timeout=5.0)
            except Exception as exc:
                errors.append(f"{key}: {exc}")
        stop = runner.stop()
        self.estopped = True
        self.estopped_at = time.time()
        return {"estopped": True, "episode_stop": stop, "robot_ui_errors": errors}

    def release(self, confirm: bool):
        if not confirm:
            raise GateError(400, "release requires confirm=true")
        self.estopped = False
        self.estopped_at = None
        return {"estopped": False}

    def state(self, runner):
        return {
            "mode": "estopped" if self.estopped else ("episode" if runner.active() else "manual"),
            "estopped": self.estopped,
            "estopped_at": self.estopped_at,
            "operator_present": self.token is not None,
            "robot_ui": robot_ui_state(self.robot_ui_base),
        }