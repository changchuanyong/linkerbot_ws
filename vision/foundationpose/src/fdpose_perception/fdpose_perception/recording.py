"""Pose validation, publication, and optional JSONL export."""

from collections import deque
import json
from pathlib import Path

import numpy as np


class Recorder:
    def __init__(
        self,
        output,
        cad_from_target,
        publish=None,
        orientation_mode="raw",
        publish_axis=None,
        *,
        class_name=None,
    ):
        self.output = Path(output) if output is not None else None
        self.cad_from_target = cad_from_target
        self.publish = publish
        self.publish_axis = publish_axis
        self.class_name = class_name
        self.display_target_pose = None
        self.axis_stabilizer = None
        if orientation_mode == "axis-stable":
            from fdpose_perception.axis_stable import AxialGaugeStabilizer

            self.axis_stabilizer = AxialGaugeStabilizer()
        self.stream = None
        self.times = deque(maxlen=600)
        self.stage_times_ms = {}
        self.translations = deque(maxlen=600)
        self.tracked_poses = 0
        self.registrations = 0
        self.checks = 0
        self.recoveries = 0
        self.resets = 0
        self.duration = 0.0
        self.init_ms = None

    def open(self):
        if self.output is not None:
            self.stream = (self.output / "poses.jsonl").open("x", encoding="utf-8")

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None

    def record_timings(self, timings_ms):
        for name, elapsed_ms in timings_ms.items():
            self.stage_times_ms.setdefault(name, deque(maxlen=600)).append(elapsed_ms)

    def write_pose(
        self,
        pose,
        frame,
        device_ms,
        stage,
        elapsed_ms,
        validation=None,
        change=None,
        timings_ms=None,
    ):
        target_pose = np.asarray(pose, dtype=float) @ self.cad_from_target
        rotation = target_pose[:3, :3]
        if (
            not np.isfinite(target_pose).all()
            or target_pose[2, 3] <= 0
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3)
            or abs(np.linalg.det(rotation) - 1) > 1e-3
        ):
            raise RuntimeError("FoundationPose returned an invalid rigid transform")
        self.display_target_pose = target_pose.copy()
        if self.axis_stabilizer is not None:
            self.display_target_pose = self.axis_stabilizer.update(
                target_pose, reset=stage == "register"
            )
        if self.stream is not None:
            record = {
                "frame": frame,
                "device_time_ms": device_ms,
                "stage": stage,
                "elapsed_ms": elapsed_ms,
                "validation": validation,
                "change_from_confirmed": change,
                "T_camera_target_m": target_pose.tolist(),
            }
            if self.class_name is not None:
                record["class_name"] = self.class_name
            if timings_ms is not None:
                record["timings_ms"] = timings_ms
            if self.axis_stabilizer is not None:
                record.update(
                    {
                        "T_camera_target_axis_stable_m": self.display_target_pose.tolist(),
                        "tube_axis_camera": self.display_target_pose[:3, 2].tolist(),
                        "axial_angle_observed": False,
                        "axis_stable_reference_reset": stage == "register",
                        "orientation_mode": "axis-stable",
                    }
                )
            self.stream.write(json.dumps(record, allow_nan=False, ensure_ascii=False) + "\n")
            self.stream.flush()
        if self.publish is not None:
            self.publish(target_pose)
        if self.publish_axis is not None:
            self.publish_axis(self.display_target_pose)
        return target_pose


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
