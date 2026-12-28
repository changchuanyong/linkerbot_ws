"""Feedback-checked A7/O6 pick and return on a stationary fixture."""

from __future__ import annotations

import math
import os
from pathlib import Path
import socket
import time
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass

from linkerbot_log import begin_grasp, event

from .ik_check import _rotation_error


def _vector(value, length, name):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{name} needs {length} numbers")
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
           for x in value):
        raise ValueError(f"{name} contains an invalid number")
    return tuple(float(x) for x in value)


def _positive(value, maximum, name):
    val, = _vector([value], 1, name)
    if not 0 < val <= maximum:
        raise ValueError(f"{name} must be in (0, {maximum}]")
    return val


@dataclass(frozen=True)
class Waypoint:
    pose: tuple
    joints: tuple


class HardwareBackend:
    """Own both interfaces for a single cycle. Faults preserve support for a load."""

    requires_object_observation = True
    supports_target_correction = True

    def __init__(self, config: dict, target, *, execute: bool):
        if not isinstance(config, Mapping) or type(execute) is not bool:
            raise ValueError("invalid hardware configuration or execute flag")
        self.execute = execute
        self.target = _vector(target, 6, "target")
        arm_side = config.get("arm_side")
        hand_side = config.get("hand_side")
        if arm_side not in ("left", "right") or hand_side != arm_side:
            raise ValueError("hardware config requires matching arm_side and hand_side in {'left', 'right'}")
        self.arm_side = self.hand_side = arm_side
        for key in ("arm_can", "hand_can", "hand_serial"):
            value = config.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key} must be specified")
            setattr(self, key, value.strip())
        if self.arm_can == self.hand_can:
            raise ValueError("A7 and O6 require distinct interfaces")
        self.tcp = _vector(config.get("tcp_offset_m"), 3, "tcp_offset_m")
        self.low = _vector(config.get("workspace_min_m"), 3, "workspace_min_m")
        self.high = _vector(config.get("workspace_max_m"), 3, "workspace_max_m")
        offset = _vector(config.get("pregrasp_offset_m"), 3, "pregrasp_offset_m")
        if any(a >= b for a, b in zip(self.low, self.high)) or math.hypot(*offset) < 0.001:
            raise ValueError("invalid workspace or pregrasp offset")
        self.lift_height = _positive(config.get("lift_height_m"), 1, "lift_height_m")
        self.pregrasp_offset = offset
        self.pregrasp = tuple(a + b for a, b in zip(self.target, offset)) + self.target[3:]
        self.lifted = (*self.target[:2], self.target[2] + self.lift_height, *self.target[3:])
        for pose in (self.target, self.pregrasp, self.lifted):
            self._check_workspace(pose)
        self.open_angles = _vector(config.get("hand_open_percent"), 6, "hand_open_percent")
        self.close_angles = _vector(config.get("hand_close_percent"), 6, "hand_close_percent")
        if any(not 0 <= x <= 100 for x in self.open_angles + self.close_angles):
            raise ValueError("O6 hand angle percentages must be in [0, 100]")
        self.contact_gap = _positive(config.get("contact_gap_percent"), 100, "contact_gap_percent")
        self.current_rise = _positive(config.get("contact_current_rise_raw"), 255, "contact_current_rise_raw")
        self.flex_span = tuple(a - b for a, b in zip(self.open_angles, self.close_angles))
        if self.flex_span[0] <= self.contact_gap or max(self.flex_span[2:]) <= self.contact_gap:
            raise ValueError("O6 grip needs closing travel on thumb flexion and an opposing finger")
        limits = _vector(config.get("hand_current_limits_raw"), 6, "hand_current_limits_raw")
        if any(not x.is_integer() or not 1 <= x <= 255 for x in limits):
            raise ValueError("O6 current limits must be six integer counts in [1,255]")
        self.current_limits = tuple(map(int, limits))
        self.max_jump = _positive(config.get("max_joint_step_rad", 0.25), math.pi, "max_joint_step_rad")
        self.velocity = _positive(config.get("velocity_rad_s", 0.15), 1.0, "velocity_rad_s")
        self.acceleration = _positive(config.get("acceleration_rad_s2", 1.0), 10.0, "acceleration_rad_s2")
        if self.acceleration < 1:
            raise ValueError("A7 acceleration minimum is 1 rad/s²")
        self.timeout = _positive(config.get("stage_timeout_s", 15.0), 300, "stage_timeout_s")
        planner = config.get("ik_backend", os.environ.get("LINKERBOT_IK_BACKEND", "curobo"))
        if planner not in ("curobo", "sdk"):
            raise ValueError("ik_backend must be 'curobo' or 'sdk'")
        self.ik_backend = planner
        self._curobo = None
        self._planner = "sdk"
        self._stack = ExitStack()
        self.arm = self.hand = None
        self.attempt = None
        self._attempt_outcome = "incomplete"
        self.routes = {}
        self._stage = "new"
        self._arm_commanded = self._hand_commanded = self._loaded = False
        self._aborted = False

    def _check_workspace(self, pose):
        if not all(lo <= x <= hi for x, lo, hi in zip(pose[:3], self.low, self.high)):
            raise ValueError(f"TCP outside calibrated workspace: {pose[:3]}")

    def __enter__(self):
        try:
            self._connect()
        except BaseException:
            self._stack.close()
            raise
        return self

    def _connect(self):
        from linkerbot_arm import A7, Pose
        from linkerbot_hand import DiscoveryConfig, SocketCANDiscoverySource, TransportKind, discover_hands

        # Abstract Unix socket names are released by the kernel even on process death.
        for interface in sorted((self.arm_can, self.hand_can)):
            lease = self._stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM))
            try:
                lease.bind("\0pipe_sorting.can." + interface)
            except OSError as error:
                raise RuntimeError(f"cannot exclusively acquire {interface}: {error}") from error
        candidate = discover_hands(
            DiscoveryConfig(channels=(self.hand_can,)), source=SocketCANDiscoverySource()
        ).require_one()
        if candidate.wire_protocol is not TransportKind.CAN or candidate.model != "O6":
            raise RuntimeError("expected O6 on the configured classic CAN channel")
        self.hand = candidate.create_hand_device()
        self._stack.callback(self.hand.close)
        self.hand.open()
        info = self.hand.get_device_info(timeout=0.5)
        if (info.model != "O6" or info.side.value != self.hand_side or
                info.serial_number != self.hand_serial):
            raise RuntimeError("wrong O6 model, side, or serial number")
        self.arm = A7(side=self.arm_side, interface_name=self.arm_can, tcp_offset=list(self.tcp),
                      world_frame="urdf")
        self._stack.callback(self.arm.close)
        self._pose_factory = Pose.from_list

    def __exit__(self, exc_type, exc_value, tb):
        if exc_type is not None and self._attempt_outcome == "incomplete":
            self._attempt_outcome = "error"
        try:
            if self._stage != "finished" and (self._arm_commanded or self._hand_commanded):
                self.abort()
        finally:
            self._stack.close()
            if self.attempt is not None:
                self.attempt.finish(self._attempt_outcome)

    def _feedback(self):
        feedback = self.arm.get_feedback()
        if len(feedback.joints) != 7 or not feedback.is_fresh(0.25):
            raise RuntimeError("stale or incomplete A7 feedback")
        if self.attempt is not None:
            self.attempt.arm_feedback(
                [joint.angle for joint in feedback.joints],
                label=self._stage, side=self.arm_side,
            )
        return feedback

    def _waypoint(self, joints):
        values = _vector(list(joints), 7, "A7 joints")
        if any(not lo <= q <= hi for q, (lo, hi) in zip(values, self.limits)):
            raise RuntimeError("A7 joint limit exceeded")
        pose = _vector(self.arm.forward_kinematics(list(values)).to_list(), 6, "A7 FK")
        self._check_workspace(pose)
        return Waypoint(pose, values)

    def _sample(self, getter, field):
        sample = getter(timeout=0.25)
        meta = sample.meta
        if (not meta.valid or meta.stale or not meta.within_declared_range or
                meta.age_s is None or not 0 <= meta.age_s <= 0.25 or
                meta.origin.value not in ("device_response", "device_report")):
            raise RuntimeError(f"untrusted O6 {field} feedback")
        return _vector(getattr(sample, field), 6, f"O6 {field}")

    def _hand_state(self):
        if any(self._sample(self.hand.get_faults, "raw")):
            raise RuntimeError("O6 reports a motor fault")
        angles = self._sample(self.hand.get_angles, "percent")
        currents = self._sample(self.hand.get_currents, "raw")
        if self.attempt is not None:
            self.attempt.hand_feedback(angles, label=self._stage, side=self.hand_side)
            self.attempt.hand_feedback(currents, label=f"{self._stage}:current",
                                      side=self.hand_side)
        return angles, currents

    def _plan(self, start, target):
        # Small Cartesian samples and continuity checks bound point-to-point moves
        # on this PP-only drive. The fixture corridor must be clear of obstacles.
        from scipy.spatial.transform import Rotation, Slerp

        distance = math.dist(start.pose[:3], target[:3])
        angle = _rotation_error(start.pose, target)
        count = max(1, math.ceil(distance / 0.012), math.ceil(angle / 0.08))
        rotations = Rotation.from_euler("zyx", [start.pose[3:][::-1], target[3:][::-1]])
        interpolate = Slerp([0, 1], rotations)
        previous = start
        result = []
        for index in range(1, count + 1):
            t = index / count
            position = tuple((1 - t) * a + t * b for a, b in zip(start.pose[:3], target[:3]))
            pose = position + tuple(interpolate(t).as_euler("zyx")[::-1])
            solution = self.arm.inverse_kinematics(self._pose_factory(list(pose)),
                                                   current_angles=list(previous.joints))
            point = self._waypoint(solution)
            if (max(abs(a-b) for a, b in zip(previous.joints, point.joints)) > self.max_jump or
                    math.dist(pose[:3], point.pose[:3]) > 0.001 or _rotation_error(pose, point.pose) > 0.01):
                raise RuntimeError("A7 IK branch jump or inaccurate FK along grasp path")
            result.append(point)
            previous = point
        return result

    def _curobo_client(self):
        if self._curobo is None:
            import sys
            repo_root = Path(__file__).resolve().parents[3]
            tools = str(repo_root / "tools")
            if tools not in sys.path:
                sys.path.insert(0, tools)
            from curobo_online import CuroboOnlineClient
            self._curobo = CuroboOnlineClient(
                side=self.arm_side, tcp_offset_m=self.tcp, repo_root=repo_root,
            )
            self._stack.callback(self._curobo.close)
        return self._curobo

    def _plan_curobo(self, start, segments):
        answer = self._curobo_client().plan(
            start.joints, segments, self.max_jump,
        )
        routes = {}
        previous = start
        for name, _pose in segments:
            segment = answer[name]
            route = []
            for row, tcp in zip(segment["q"], segment["tcp_poses"], strict=True):
                point = self._waypoint(row)
                if (math.dist(point.pose[:3], tcp[:3]) > 0.001
                        or _rotation_error(point.pose, tcp) > 0.01):
                    raise RuntimeError("cuRobo and SDK kinematics disagree on TCP pose")
                if max(abs(a - b) for a, b in zip(previous.joints, point.joints)) > self.max_jump:
                    raise RuntimeError("cuRobo route exceeds joint continuity bound")
                route.append(point)
                previous = point
            routes[name] = route
        return routes

    def _plan_routes(self, start, segments):
        if self.ik_backend == "curobo":
            try:
                routes = self._plan_curobo(start, segments)
            except Exception as exc:
                event("planner_fallback", backend="sdk", reason=f"{type(exc).__name__}: {exc}")
            else:
                self._planner = "curobo"
                event("planner", backend="curobo",
                      waypoints={name: len(route) for name, route in routes.items()})
                return routes
        routes = {}
        previous = start
        for name, pose in segments:
            route = self._plan(previous, pose)
            routes[name] = route
            previous = route[-1]
        self._planner = "sdk"
        event("planner", backend="sdk",
              waypoints={name: len(route) for name, route in routes.items()})
        return routes

    def prepare(self):
        if self._stage != "new" or self.arm is None:
            raise RuntimeError("open a fresh hardware session before preparing")
        self._hand_state()
        feedback = self._feedback()
        if max(abs(j.velocity) for j in feedback.joints) > 0.1 or self.arm.is_moving():
            raise RuntimeError("A7 must be stationary for planning")
        self.limits = tuple(_vector(pair, 2, "joint limit") for pair in self.arm.get_joint_limits())
        if len(self.limits) != 7 or any(lo >= hi for lo, hi in self.limits):
            raise RuntimeError("invalid A7 joint limits")
        self.start = self._waypoint([j.angle for j in feedback.joints])
        self.routes = self._plan_routes(self.start, (
            ("approach", self.pregrasp), ("descend", self.target), ("lift", self.lifted),
        ))
        self.attempt = begin_grasp("fixed", plan={
            "side": self.arm_side,
            "planner": self._planner,
            "target": self.target,
            "pregrasp": self.pregrasp,
            "lifted": self.lifted,
            "routes": {
                name: [{"joints": list(point.joints), "pose": list(point.pose)}
                       for point in route]
                for name, route in self.routes.items()
            },
            "execute": self.execute,
        })
        self._stage = "prepared"
        if not self.execute:
            self._attempt_outcome = "preflight"
            self.attempt.finish("preflight")
        return {"planned_waypoints": {k: len(v) for k, v in self.routes.items()}}

    def _stage_event(self, name):
        if self.attempt is not None:
            self.attempt.stage(name, side=self.arm_side)

    def _guard(self, stage):
        if not self.execute or self._stage != stage or self._aborted:
            raise RuntimeError(f"hardware actuation requires execute and phase {stage}")
        return self._feedback()

    def _set_hand_angles(self, angles):
        # O6 angle commands terminate at DISPATCHED. Position/contact is then
        # measured by active telemetry reads, independent of command delivery.
        if self.attempt is not None:
            self.attempt.hand_command(angles, label=self._stage, side=self.hand_side)
        command = self.hand.set_percent_angles(angles)
        if command.wait(timeout=0.5).value != "dispatched":
            raise RuntimeError(f"O6 angle command did not dispatch: {command.stage.value}")

    def _open(self):
        self._hand_commanded = True
        self._set_hand_angles(self.open_angles)
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            self._feedback()
            angles, currents = self._hand_state()
            if max(abs(a-b) for a, b in zip(angles, self.open_angles)) <= 2.0:
                self.baseline = currents
                self._loaded = False
                return
            time.sleep(0.03)
        raise TimeoutError("O6 failed to reach open posture")

    def open_hand(self):
        self._stage_event("open")
        self._at_waypoint("prepared", self.start)
        issued = time.monotonic()
        command = self.hand.set_current_limits(self.current_limits)
        if command.wait(timeout=0.5).value != "acknowledged":
            raise RuntimeError("O6 did not acknowledge current limits")
        limits = self.hand.get_current_limits(timeout=0.25)
        meta = limits.meta
        if (not meta.valid or meta.stale or not meta.within_declared_range or
                meta.origin.value != "device_config_response" or
                meta.age_s is None or not 0 <= meta.age_s <= min(0.25, time.monotonic() - issued) or
                tuple(limits.raw) != self.current_limits):
            raise RuntimeError("O6 current-limit echo mismatch")
        self._open()
        self._stage = "open"

    def _check_enabled(self):
        # The pinned A7 SDK exposes no arm-level enable read and enable() clears
        # errors. Only observe the seven drive enable registers; never reset a fault.
        from linkerbot_arm.arm.a7.motor import InternalSensorType

        if len(self.arm._motors) != 7 or not all(
                m._read_register(InternalSensorType.ENABLED, timeout_s=0.25)[0] == 1
                for m in self.arm._motors):
            raise RuntimeError("operator must inspect A7 faults and enable all seven drives in PP mode")

    def _at_waypoint(self, stage, waypoint):
        self._guard(stage)
        self._check_enabled()
        feedback = self._feedback()
        measured = self._waypoint([j.angle for j in feedback.joints])
        if (max(abs(a - b) for a, b in zip(measured.joints, waypoint.joints)) > 0.015 or
                max(abs(j.velocity) for j in feedback.joints) > 0.1 or self.arm.is_moving() or
                math.dist(measured.pose[:3], waypoint.pose[:3]) > 0.003 or
                _rotation_error(measured.pose, waypoint.pose) > 0.025):
            raise RuntimeError(f"A7 left its planned stationary waypoint in {stage}")
        return measured

    def _contacts(self, angles, currents):
        # thumb_abd is a lateral axis, not a second opposing finger.
        return [i for i in (0, 2, 3, 4, 5) if
                angles[i] - self.close_angles[i] >= self.contact_gap and
                self.open_angles[i] - angles[i] >= 1 and
                currents[i] - self.baseline[i] >= self.current_rise]

    def _check_grip(self):
        angles, currents = self._hand_state()
        contacts = self._contacts(angles, currents)
        if 0 not in contacts or len(contacts) < 2:
            raise RuntimeError("opposing O6 grip evidence lost")
        return {"contact_channels": contacts, "currents_raw": list(currents),
                "angles_percent": list(angles)}

    def _travel(self, path):
        deadline = time.monotonic() + self.timeout
        for index, goal in enumerate(path, start=1):
            state = self._feedback()
            if time.monotonic() >= deadline:
                raise TimeoutError("A7 path deadline exceeded")
            if max(abs(j.angle - q) for j, q in zip(state.joints, goal.joints)) > self.max_jump + 0.01:
                raise RuntimeError("A7 departed from planned path")
            if self._loaded:
                self._check_grip()
            self._arm_commanded = True
            issued = time.monotonic()
            if self.attempt is not None:
                self.attempt.arm_command(
                    goal.joints, label=f"{self._stage}:{index}", side=self.arm_side
                )
            self.arm.move_j(list(goal.joints), blocking=False)
            while time.monotonic() < deadline:
                feedback = self._feedback()
                measured = self._waypoint([j.angle for j in feedback.joints])
                if self._loaded:
                    self._check_grip()
                else:
                    if any(self._sample(self.hand.get_faults, "raw")):
                        raise RuntimeError("O6 reports a motor fault during movement")
                if (not self.arm.is_moving() and feedback.oldest_received_at >= issued and
                        max(abs(a-b) for a, b in zip(measured.joints, goal.joints)) <= 0.015 and
                        max(abs(j.velocity) for j in feedback.joints) <= 0.1 and
                        math.dist(measured.pose[:3], goal.pose[:3]) <= 0.003 and
                        _rotation_error(measured.pose, goal.pose) <= 0.025):
                    self.arm.wait_motion_done()
                    break
                time.sleep(0.02)
            else:
                raise TimeoutError("A7 did not reach grasp waypoint")

    def approach(self):
        self._stage_event("approach")
        self._at_waypoint("open", self.start)
        self.arm.set_velocities([self.velocity] * 7)
        self.arm.set_accelerations([self.acceleration] * 7)
        self._travel(self.routes["approach"])
        self._stage = "approached"

    def correct_target(self, target):
        """Replan from the stationary pregrasp waypoint to a fresh vision goal."""
        self._stage_event("correct")
        if self._stage != "approached" or self._aborted:
            raise RuntimeError("target correction is only allowed at the pregrasp waypoint")
        target = _vector(target, 6, "corrected target")
        self._at_waypoint("approached", self.routes["approach"][-1])
        pregrasp = tuple(a + b for a, b in zip(target[:3], self.pregrasp_offset)) + target[3:]
        lifted = (*target[:2], target[2] + self.lift_height, *target[3:])
        for pose in (target, pregrasp, lifted):
            self._check_workspace(pose)

        feedback = self._feedback()
        current = self._waypoint([joint.angle for joint in feedback.joints])
        if max(abs(joint.velocity) for joint in feedback.joints) > 0.1 or self.arm.is_moving():
            raise RuntimeError("A7 must be stationary before correcting the target")
        routes = self._plan_routes(current, (
            ("approach", pregrasp), ("descend", target), ("lift", lifted),
        ))

        self.target, self.pregrasp, self.lifted = target, pregrasp, lifted
        self.routes = routes
        self._travel(self.routes["approach"])
        return {"target_sdk_pose": list(target),
                "planned_waypoints": {name: len(path) for name, path in routes.items()}}

    def descend(self):
        self._stage_event("descend")
        self._at_waypoint("approached", self.routes["approach"][-1])
        self._travel(self.routes["descend"])
        self._stage = "at_target"

    def close_hand(self):
        self._stage_event("close")
        self._at_waypoint("at_target", self.routes["descend"][-1])
        self._set_hand_angles(self.close_angles)
        deadline = time.monotonic() + self.timeout
        stable_since = None
        while time.monotonic() < deadline:
            self._feedback()
            angles, currents = self._hand_state()
            contacts = self._contacts(angles, currents)
            if 0 in contacts and len(contacts) >= 2:
                if stable_since is None:
                    stable_since = time.monotonic()
                elif time.monotonic() - stable_since >= 0.25:
                    self._loaded = True
                    self._stage = "gripped"
                    return
            else:
                stable_since = None
            time.sleep(0.03)
        raise TimeoutError("O6 closure produced no sustained opposing contact evidence")

    def lift(self):
        self._stage_event("lift")
        self._at_waypoint("gripped", self.routes["descend"][-1])
        self._travel(self.routes["lift"])
        self._stage = "lifted"

    def verify_lift(self):
        measured = self._at_waypoint("lifted", self.routes["lift"][-1])
        return {**self._check_grip(), "tcp_rise_m": measured.pose[2] - self.target[2]}

    def lower_to_fixture(self):
        self._stage_event("lower")
        self._at_waypoint("lifted", self.routes["lift"][-1])
        self._travel([*reversed(self.routes["lift"][:-1]), self.routes["descend"][-1]])
        self._stage = "returned"

    def finish(self):
        self._stage_event("finish")
        self._at_waypoint("returned", self.routes["descend"][-1])
        self._open()
        self._travel([*reversed(self.routes["descend"][:-1]), self.routes["approach"][-1]])
        self._stage = "finished"
        self._attempt_outcome = "ok"
        if self.attempt is not None:
            self.attempt.finish("ok")

    def abort(self):
        if self._aborted:
            return
        self._aborted = True
        self._attempt_outcome = "aborted"
        try:
            if self._arm_commanded:
                self.arm.emergency_stop()
                event("safety.stop", level="warning", holding=self._loaded, result="sent")
        finally:
            if self._hand_commanded and not self._loaded:
                angles = self._sample(self.hand.get_angles, "percent")
                self._set_hand_angles(angles)
