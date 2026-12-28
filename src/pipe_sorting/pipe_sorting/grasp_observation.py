"""Observe one stationary pipe with an independently mounted camera."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from functools import partial

from .geometry import pose_to_transform, quaternion_to_zyx_euler


@dataclass(frozen=True)
class _Pose:
    xyz: tuple[float, ...]
    xyzw: tuple[float, ...]

    @classmethod
    def read(cls, message):
        p, q = message.pose.position, message.pose.orientation
        xyz = (p.x, p.y, p.z)
        xyzw = (q.x, q.y, q.z, q.w)
        norm = math.hypot(*xyzw)
        if not all(map(math.isfinite, xyz)) or not 0.99 <= norm <= 1.01:
            raise ValueError("invalid vision position or quaternion")
        return cls(xyz, tuple(v / norm for v in xyzw))


@dataclass(frozen=True)
class _Sample:
    stamp: int
    target: _Pose
    tcp: _Pose | None


def _angle(a, b):
    dot = min(1.0, abs(sum(i*j for i, j in zip(a, b))))
    return 2.0 * math.acos(dot)


def _tube_axis(pose):
    rotation = pose_to_transform((0., 0., 0.), pose.xyzw)
    return tuple(rotation[i][2] for i in range(3))


class GraspObserver:
    """Consume the original acquisition stamps from the two pose-bridge outputs."""

    def __init__(self, config, *, commanded_lift_m=None):
        self.candidate_topic = config.get("candidate_topic", "/pipe_sorting/candidate_tcp")
        self.target_topic = config.get("target_topic", "/pipe_sorting/target_base")
        if not all(isinstance(t, str) and t.startswith("/") for t in
                   (self.candidate_topic, self.target_topic)) or self.candidate_topic == self.target_topic:
            raise ValueError("specify distinct absolute candidate_topic and target_topic")
        self.frame = config.get("base_frame", "Base_Link")
        if self.frame != "Base_Link":
            raise ValueError("observation base_frame must match A7 SDK Base_Link")

        def positive(key, default=None):
            value = config.get(key, default)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"observation {key} must be a positive finite number")
            return float(value)

        self.samples = config.get("samples", 4)
        if type(self.samples) is not int or self.samples < 2:
            raise ValueError("observation samples must be an integer >= 2")
        self.timeout = positive("timeout_sec", 5.0)
        self.max_age = positive("max_age_sec", 0.5)
        self.min_span = positive("min_span_sec", 0.15)
        self.max_gap = positive("max_gap_sec", 0.35)
        self.pos_tol = positive("position_tolerance_m", 0.005)
        self.angle_tol = positive("angle_tolerance_rad", 0.12)
        self.lateral_tol = positive("lateral_tolerance_m", 0.02)
        self.min_lift = positive("min_lift_m")
        if self.min_lift <= 2 * self.pos_tol:
            raise ValueError("min_lift_m must exceed twice position_tolerance_m")
        if commanded_lift_m is not None and (
            type(commanded_lift_m) not in (float, int)
            or not math.isfinite(commanded_lift_m) or commanded_lift_m < self.min_lift
        ):
            raise ValueError("commanded lift must be finite and at least min_lift_m")
        self.commanded_lift = commanded_lift_m
        if self.min_span >= min(self.timeout, self.max_age):
            raise ValueError("min_span_sec must be shorter than timeout_sec and max_age_sec")
        axis = config.get("up_axis_base", [0., 0., 1.])
        if (not isinstance(axis, (tuple, list)) or len(axis) != 3
                or not all(type(v) in (float, int) for v in axis)
                or not math.isclose(math.hypot(*axis), 1., abs_tol=1e-5)):
            raise ValueError("up_axis_base must be a unit vector in Base_Link")
        self.up = tuple(v / math.hypot(*axis) for v in axis)
        self.context = self.node = self.executor = None
        self._baseline = None

    def __enter__(self):
        import rclpy
        from geometry_msgs.msg import PoseStamped
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import QoSProfile, ReliabilityPolicy

        self.context = Context()
        try:
            rclpy.init(args=[], context=self.context)
            self.node = rclpy.create_node("pipe_grasp_observer", context=self.context,
                                          use_global_arguments=False)
            qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
            for kind, topic in (("target", self.target_topic), ("tcp", self.candidate_topic)):
                self.node.create_subscription(PoseStamped, topic, partial(self._receive, kind), qos)
            self.executor = SingleThreadedExecutor(context=self.context)
            self.executor.add_node(self.node)
            self._baseline = None
            self._last_clock = 0
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *_):
        if self.executor is not None:
            self.executor.shutdown()
        if self.node is not None:
            self.node.destroy_node()
        if self.context is not None and self.context.ok():
            self.context.shutdown()
        self.executor = self.node = self.context = None
        self._baseline = None

    def _now(self):
        now = self.node.get_clock().now().nanoseconds
        if now < self._last_clock:
            raise RuntimeError("ROS clock moved backwards during object observation")
        self._last_clock = now
        return now

    def _receive(self, kind, msg):
        if kind == "tcp" and not self._need_tcp:
            return
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        now = self._now()
        if (msg.header.frame_id != self.frame or stamp <= self._start or stamp <= self._last[kind]
                or not 0 <= now - stamp <= self.max_age * 1e9):
            return
        pose = _Pose.read(msg)
        self._last[kind] = stamp
        if not self._need_tcp:
            self._ready.append(_Sample(stamp, pose, None))
            return
        for key in list(self._pending):
            if now - key > self.max_age * 1e9 or key < min(self._last.values()):
                del self._pending[key]
        pair = self._pending.setdefault(stamp, {})
        pair[kind] = pose
        if "target" in pair and "tcp" in pair:
            self._ready.append(_Sample(stamp, pair["target"], pair["tcp"]))
            del self._pending[stamp]

    def _consistent(self, first, second):
        if math.dist(first.target.xyz, second.target.xyz) > self.pos_tol:
            return False
        # Yaw of the cylindrical pipe may be ambiguous. Test orientation only
        # for a TCP command; lift verification uses the independent pipe centre.
        if second.tcp is None:
            return True
        return (math.dist(first.tcp.xyz, second.tcp.xyz) <= self.pos_tol
                and _angle(first.tcp.xyzw, second.tcp.xyzw) <= self.angle_tol)

    def _window(self, need_tcp):
        if self.executor is None:
            raise RuntimeError("use GraspObserver as a context manager")
        self._need_tcp = need_tcp
        self._pending = {}
        self._ready = deque()
        self._last = {"target": 0, "tcp": 0}
        self._start = self._now()
        deadline = time.monotonic() + self.timeout
        window = deque()
        while self.context.ok():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            self.executor.spin_once(timeout_sec=min(0.1, remaining))
            while self._ready:
                sample = self._ready.popleft()
                now = self._now()
                if now - sample.stamp > self.max_age * 1e9:
                    continue
                while window and now - window[0].stamp > self.max_age * 1e9:
                    window.popleft()
                if window and (sample.stamp - window[-1].stamp > self.max_gap * 1e9
                               or not all(self._consistent(item, sample) for item in window)):
                    window.clear()
                window.append(sample)
                if (len(window) >= self.samples
                        and sample.stamp - window[0].stamp >= self.min_span * 1e9):
                    return list(window)
        raise RuntimeError("timed out waiting for fresh, stable pipe observations in Base_Link")

    def acquire(self):
        self._baseline = None
        window = self._window(need_tcp=True)
        self._baseline = window[-1]
        tcp = self._baseline.tcp
        return tcp.xyz + quaternion_to_zyx_euler(tcp.xyzw)

    def check_target(self):
        if self._baseline is None:
            raise RuntimeError("acquire a stationary target first")
        window = self._window(need_tcp=True)
        if not all(self._consistent(self._baseline, item) for item in window):
            raise RuntimeError("pipe or candidate TCP moved since acquisition")
        return {"samples": len(window)}

    def refresh_target(self):
        """Return a fresh TCP goal if the stationary target stayed within tolerance."""
        if self._baseline is None:
            raise RuntimeError("acquire a stationary target first")
        window = self._window(need_tcp=True)
        if not all(self._consistent(self._baseline, item) for item in window):
            raise RuntimeError("pipe or candidate TCP moved beyond correction tolerance")
        tcp = window[-1].tcp
        return {
            "target_sdk_pose": tcp.xyz + quaternion_to_zyx_euler(tcp.xyzw),
            "samples": len(window),
        }

    def verify_lift(self):
        if self._baseline is None:
            raise RuntimeError("acquire a stationary target first")
        window = self._window(need_tcp=False)
        heights, lateral = [], []
        for item in window:
            delta = tuple(v-b for v, b in zip(item.target.xyz, self._baseline.target.xyz))
            height = sum(v*n for v, n in zip(delta, self.up))
            heights.append(height)
            lateral.append(math.hypot(*(v-height*n for v, n in zip(delta, self.up))))
        metrics = {"samples": len(window), "lift_m": min(heights), "lateral_drift_m": max(lateral)}
        too_high = self.commanded_lift is not None and max(heights) > self.commanded_lift + 2*self.pos_tol
        if metrics["lift_m"] < self.min_lift or metrics["lateral_drift_m"] > self.lateral_tol or too_high:
            raise RuntimeError(f"pipe lift not confirmed by vision: {metrics}")
        return metrics

    def verify_return(self):
        """Observe the pipe back at its starting pose before releasing the fingers."""
        if self._baseline is None:
            raise RuntimeError("acquire a stationary target first")
        window = self._window(need_tcp=False)
        origin = self._baseline.target
        axis = _tube_axis(origin)
        position_error = max(math.dist(origin.xyz, item.target.xyz) for item in window)
        axis_error = 0.
        for item in window:
            dot = sum(a * b for a, b in zip(axis, _tube_axis(item.target)))
            axis_error = max(axis_error, math.acos(max(-1., min(1., dot))))
        metrics = {"position_error_m": position_error, "axis_error_rad": axis_error, "samples": len(window)}
        if position_error > self.pos_tol or axis_error > self.angle_tol:
            raise RuntimeError(f"pipe return not confirmed by vision: {metrics}")
        return metrics
