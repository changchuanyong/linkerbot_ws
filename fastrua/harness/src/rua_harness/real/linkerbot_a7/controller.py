"""Persistent A7 + O6 controller with the Fast-RUA safety rails.

One CAN holder per process; read-only by default. Every goto preflights the
whole sampled path (table guard, workspace box, multi-seed IK, joint-delta
cap) before the first motor command. Motion failures latch `failure` and
disable further motion for the session; a loaded hand is never auto-released.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import _workspace, pose_bridge
from .gripper_map import (
    holding_from_close,
    opening_from_percent,
    percent_for_opening,
    width_from_opening,
)
from .table_guard import GuardRefused, TableGuard

STEP_S = 1.0 / 15.0  # training step grid


class MotionDisabled(RuntimeError):
    """Motion requested while allow_motion is off or calibration unreviewed."""


def _default_arm_factory(config):
    root = _workspace.find_workspace_root(config.get("workspace_root"))
    _workspace.ensure_tools(root)
    from workspace_sdk import use_sdk

    use_sdk("arm")
    from linkerbot_arm import A7
    from can_identity import resolve_arm

    robot = config["robot"]
    return A7(
        side=robot["side"],
        interface_name=resolve_arm(robot["arm_can"], robot["side"]),
        tcp_offset=[0.0, 0.0, 0.0],
        world_frame=robot.get("world_frame", "urdf"),
    )


def _default_hand_factory(config):
    root = _workspace.find_workspace_root(config.get("workspace_root"))
    _workspace.ensure_tools(root)
    import grasp_pipe

    robot = config["robot"]
    return grasp_pipe.connect_o6(robot["side"], robot["hand_can"])


class A7O6Controller:
    def __init__(self, config, *, allow_motion=False, log=None,
                 arm_factory=None, hand_factory=None, pose_factory=None):
        self.config = config
        self.allow_motion = bool(allow_motion)
        self.log = log or (lambda event: None)
        self.T_flange_tcp = np.asarray(config["tcp"]["T_flange_tcp"], dtype=float)
        self.guard = TableGuard(config)
        self._arm_factory = arm_factory or _default_arm_factory
        self._hand_factory = hand_factory or _default_hand_factory
        self._pose_factory = pose_factory
        self._arm = None
        self._hand = None
        self._Pose = None
        self._enabled = False
        self._holding = False
        self._percent = None
        self.failure = None
        self.home_tcp = None
        self.gripper_in_flight = False
        self.audit = []
        self.stop_request = None  # set by the session (operator q / Ctrl+C)
        self.sleep = time.sleep
        self.clock = time.monotonic

    @property
    def motion_speed_m_s(self) -> float:
        return float(self.config["motion_speed_m_s"])

    @property
    def table_guard(self):
        return self.guard

    # -- lifecycle ---------------------------------------------------------
    def open_readonly(self):
        if self._arm is not None:
            return
        self._arm = self._arm_factory(self.config)
        self._hand = self._hand_factory(self.config)
        if self._pose_factory is None:
            from linkerbot_arm import Pose

            self._Pose = Pose
        else:
            self._Pose = self._pose_factory
        self._percent = list(self._hand.get_angles(timeout=1.0).percent)
        self._record("open_readonly", {"guard": self.guard.describe()})

    def close(self):
        """Close connections; never disable a loaded hand (workspace rule)."""
        if self._arm is None:
            return
        try:
            if self._enabled and not self._holding:
                self._arm.disable()
            elif self._enabled and self._holding:
                self.log({"event": "close_skip_disable", "reason": "hand may be loaded"})
        finally:
            try:
                self._arm.close()
            finally:
                self._hand.close()
            self._arm = None
            self._hand = None
            self._enabled = False

    def stop(self):
        if self._arm is not None:
            self._arm.emergency_stop()
        self._record("stop", {})

    def stop_owned_execution(self) -> dict:
        """Operator-stop contract (upstream OperatorEpisode._record_stop).

        Cancel only what this controller owns: software emergency stop, then
        confirm the arm actually settled. Never homes or releases a loaded hand.
        """
        if self._arm is None:
            return {"status": "controller_not_opened", "confirmed": True}
        try:
            self._arm.emergency_stop()
        except Exception as exc:  # noqa: BLE001 - report unconfirmed, operator inspects
            self._record("stop_owned_execution", {"confirmed": False, "error": str(exc)})
            return {"status": "emergency_stop_failed", "confirmed": False}
        import goto_pose

        confirmed = goto_pose._settle(self._arm, 2.0)
        result = {"status": "stopped" if confirmed else "unconfirmed",
                  "confirmed": bool(confirmed)}
        self._record("stop_owned_execution", result)
        return result

    # -- state -------------------------------------------------------------
    def snapshot(self) -> dict:
        pose = self._arm.get_pose()
        pose6 = [pose.x, pose.y, pose.z, pose.rx, pose.ry, pose.rz]
        T_base_flange = pose_bridge.tcp_from_sdk_pose(pose6, np.eye(4))
        feedback = self._arm.get_feedback()
        return {
            "tcp": pose_bridge.tcp_from_sdk_pose(pose6, self.T_flange_tcp),
            "T_base_flange": T_base_flange,
            "q": list(self._arm.get_angles()),
            "percent": list(self._hand.get_angles(timeout=1.0).percent),
            "fresh": bool(feedback.is_fresh(0.2)),
        }

    def set_home(self, T_base_tcp):
        self.home_tcp = np.asarray(T_base_tcp, dtype=float).copy()

    # -- motion ------------------------------------------------------------
    def _require_motion(self, dry_run: bool):
        if self.failure:
            raise RuntimeError(f"controller latched failure: {self.failure}")
        if dry_run:
            return
        if not self.allow_motion:
            raise MotionDisabled("allow_motion is False; read-only session")
        review = self.config.get("calibration_review", {})
        if review.get("status") != "validated":
            raise MotionDisabled(
                "calibration_review.status != validated; run Stage A and sign off "
                f"(current: {review.get('status')!r})"
            )

    def _preflight(self, T_start, q_start, waypoints):
        """Guard + chained multi-seed IK over waypoints; no motor commands."""
        import goto_pose

        self.guard.check_path(waypoints, label="path")
        limits = self._arm.get_joint_limits()
        q_prev = list(q_start)
        plan = []
        for index, T_wp in enumerate(waypoints):
            sdk6 = pose_bridge.sdk_pose_from_tcp(T_wp, self.T_flange_tcp)
            target = self._Pose.from_list(sdk6)
            best = goto_pose._solve_ik(self._arm, target, q_prev, q_prev, limits)
            if best is None:
                return None, {
                    "moved": False, "reached": False, "blocked": False, "steps": 0,
                    "err_m": None, "err_deg": None,
                    "reach": {"ok": False, "why": f"IK unreachable at waypoint {index}"},
                }
            movement, solution = best[0], best[1]
            if movement > float(self.config.get("max_joint_delta_rad", 0.3)):
                return None, {
                    "moved": False, "reached": False, "blocked": False, "steps": 0,
                    "err_m": None, "err_deg": None,
                    "reach": {"ok": False,
                              "why": f"joint jump {movement:.3f} rad > cap at waypoint {index}"},
                }
            plan.append((target, solution))
            q_prev = list(solution)
        return plan, None

    def preflight_path(self, targets) -> dict:
        """Read-only reachability of a chained TCP path (used by arc dry_run)."""
        start = self.snapshot()
        T_prev, q_prev = start["tcp"], list(start["q"])
        waypoints = []
        for T in targets:
            T = np.asarray(T, dtype=float)
            self.guard.check_pose(T, label="path target")
            waypoints.extend(pose_bridge.path_waypoints(T_prev, T))
            T_prev = T
        plan, reject = self._preflight(start["tcp"], q_prev, waypoints)
        if reject is not None:
            return reject["reach"]
        return {"ok": True, "why": f"chained IK preflight over {len(plan)} waypoints"}

    def goto(self, T_base_tcp, *, speed=None, dry_run=False) -> dict:
        self._require_motion(dry_run)
        T_goal = np.asarray(T_base_tcp, dtype=float)
        start = self.snapshot()
        T_start = start["tcp"]
        self.guard.check_pose(T_goal, label="goto target")
        waypoints = pose_bridge.path_waypoints(
            T_start, T_goal,
            max_step_m=0.03, max_step_deg=5.0,
        )
        plan, reject = self._preflight(T_start, start["q"], waypoints)
        if reject is not None:
            self._record("goto_preflight_rejected", reject)
            return reject

        if dry_run:
            result = {
                "moved": False, "reached": True, "blocked": False, "steps": 0,
                "err_m": 0.0, "err_deg": 0.0, "dry_run": True,
                "reach": {"ok": True, "why": "preflight only; motors not enabled"},
            }
            self._record("goto_dry_run", {"waypoints": len(plan)})
            return result

        import goto_pose

        cfg = self.config
        velocity = min(float(speed or cfg["motion_speed_m_s"]), float(cfg["max_speed_m_s"]))
        if not self._enabled:
            self._arm.enable()
            self._enabled = True
        self._arm.set_velocities([float(cfg["joint_velocity_rad_s"])] * 7)
        self._arm.set_accelerations([float(cfg["joint_acceleration_rad_s2"])] * 7)

        t0 = time.monotonic()
        err_m = err_deg = None
        blocked = False
        try:
            for target, _solution in plan:
                self._arm.move_l(
                    target,
                    max_velocity=velocity,
                    max_angular_velocity=float(cfg.get("approach_angular_velocity_rad_s", 0.3)),
                    acceleration=float(cfg.get("approach_acceleration_m_s2", 0.2)),
                    angular_acceleration=float(cfg.get("approach_angular_acceleration_rad_s2", 1.0)),
                    current_pose=self._arm.get_pose(),
                    current_angles=list(self._arm.get_angles()),
                )
                if not goto_pose._settle(self._arm, float(cfg.get("settle_timeout_s", 3.0))):
                    blocked = True
                    break
                err_m, err_rad = goto_pose._pose_errors(target, self._arm.get_pose())
                err_deg = math.degrees(err_rad)
                if (err_m > float(cfg.get("position_tolerance_m", 0.005))
                        or err_rad > float(cfg.get("rotation_tolerance_rad", 0.02))):
                    blocked = True
                    break
        except Exception as exc:
            try:
                self._arm.emergency_stop()
            except Exception:
                pass
            self.failure = f"goto motion failed: {exc}"
            self._record("goto_failure", {"error": str(exc)})
            raise RuntimeError(self.failure) from exc

        steps = max(1, math.ceil((time.monotonic() - t0) / STEP_S))
        reached = not blocked and err_m is not None and (
            err_m <= float(cfg.get("position_tolerance_m", 0.005))
            and math.radians(err_deg) <= float(cfg.get("rotation_tolerance_rad", 0.02))
        )
        result = {
            "moved": True, "reached": bool(reached), "blocked": bool(blocked),
            "steps": steps, "err_m": err_m, "err_deg": err_deg,
            "reach": {"ok": True, "why": "A7 MoveL segments + multi-seed IK preflight"},
        }
        self._record("goto", {"waypoints": len(plan), **result})
        return result

    def home(self) -> dict:
        if self.home_tcp is None:
            raise RuntimeError("home pose not set; backend must set episode-start TCP")
        return self.goto(self.home_tcp)

    # -- hand --------------------------------------------------------------
    def gripper(self, opening, *, preset=None) -> dict:
        if self.failure:
            raise RuntimeError(f"controller latched failure: {self.failure}")
        if not self.allow_motion:
            raise MotionDisabled("allow_motion is False; read-only session")
        cfg = self.config["gripper"]
        preset = preset or cfg.get("close_preset", "pipe")
        target = percent_for_opening(opening, self.config, preset=preset)

        import grasp_pipe

        self.gripper_in_flight = True
        try:
            reached = grasp_pipe.close_o6(
                self._hand, target, float(cfg.get("speed", 100)),
                float(cfg.get("timeout_s", 12.0)),
            )
        finally:
            self.gripper_in_flight = False
        self._percent = list(self._hand.get_angles(timeout=1.0).percent)
        closing = float(opening) == 0.0
        self._holding = closing and holding_from_close(reached)
        actual_opening = opening_from_percent(self._percent)
        result = {
            "reached": bool(reached),
            "holding": bool(self._holding),
            "percent": self._percent,
            "opening": actual_opening,
            "width_m": width_from_opening(actual_opening, float(cfg.get("nominal_stroke_m", 0.10))),
        }
        self._record("gripper", {"opening": float(opening), "preset": preset, **result})
        return result

    # -- audit -------------------------------------------------------------
    def _record(self, op, payload):
        entry = {"t": time.time(), "op": op, **payload}
        self.audit.append(entry)
        self.log(entry)

    def write_audit(self, path):
        Path(path).write_text(json.dumps(self.audit, indent=2, default=str), encoding="utf-8")