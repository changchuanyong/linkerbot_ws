"""Common trajectory metrics and collision validation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np
from scipy.spatial.transform import Rotation

from .types import Trajectory


@dataclass(frozen=True)
class CollisionSample:
    colliding: bool
    clearance_m: float | None = None
    pair: str | None = None
    mode: str | None = None
    available: bool = True


CollisionChecker = Callable[[np.ndarray, str], CollisionSample]
FK = Callable[[np.ndarray], tuple[float, float, float, float, float, float]]


def pose_error(target, actual) -> tuple[float, float]:
    target = np.asarray(target, dtype=float)
    actual = np.asarray(actual, dtype=float)
    position = float(np.linalg.norm(target[:3] - actual[:3]))
    target_rot = Rotation.from_euler("zyx", target[3:][::-1]).as_matrix()
    actual_rot = Rotation.from_euler("zyx", actual[3:][::-1]).as_matrix()
    cosine = max(-1.0, min(1.0, (float(np.trace(target_rot @ actual_rot.T)) - 1.0) / 2.0))
    return position, float(math.acos(cosine))


def densify_with_index(q: np.ndarray, max_joint_step_rad: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """Densify q and return each dense sample's raw waypoint index."""
    q = np.asarray(q, dtype=float)
    if q.ndim != 2 or q.shape[1] != 7:
        raise ValueError("q must have shape [T, 7]")
    if max_joint_step_rad <= 0 or not math.isfinite(max_joint_step_rad):
        raise ValueError("max_joint_step_rad must be positive and finite")
    points = [q[0]]
    indices = [0]
    for raw_index, (start, end) in enumerate(zip(q[:-1], q[1:]), start=1):
        count = max(1, int(math.ceil(float(np.max(np.abs(end - start))) / max_joint_step_rad)))
        for index in range(1, count + 1):
            points.append(start + (end - start) * (index / count))
            indices.append(raw_index)
    return np.asarray(points, dtype=float), np.asarray(indices, dtype=int)


def densify(q: np.ndarray, max_joint_step_rad: float = 0.01) -> np.ndarray:
    return densify_with_index(q, max_joint_step_rad)[0]


def _path_length(values: np.ndarray) -> float:
    if len(values) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(values, axis=0), axis=1).sum())


def validate_trajectory(
    trajectory: Trajectory,
    *,
    target_pose_zyx: tuple[float, ...] | None,
    fk: FK | None,
    collision_checker: CollisionChecker | None,
    joint_limits: tuple[tuple[float, float], ...] | None,
    collision_sample_step_rad: float = 0.01,
) -> dict:
    q = trajectory.q
    finite = bool(np.isfinite(q).all())
    within_limits = True
    if joint_limits is not None:
        within_limits = all(
            low - 1e-8 <= value <= high + 1e-8
            for row in q for value, (low, high) in zip(row, joint_limits)
        )
    if fk is not None:
        raw_tcp = np.asarray([fk(row) for row in q], dtype=float)
    elif trajectory.tcp_poses is not None:
        raw_tcp = trajectory.tcp_poses
    else:
        raw_tcp = None
    position_error = rotation_error = None
    if target_pose_zyx is not None and raw_tcp is not None:
        position_error, rotation_error = pose_error(target_pose_zyx, raw_tcp[-1])
    ik_success = bool(finite and within_limits and position_error is not None and position_error <= 1e-3 and rotation_error <= 0.01)

    dense_q, dense_raw = densify_with_index(q, collision_sample_step_rad)
    dense_stage = [trajectory.stages[index] for index in dense_raw]
    collision_samples: list[dict] = []
    min_clearance = None
    frame_clearance: list[float | None] = [None] * len(q)
    collision_free = collision_checker is not None
    if collision_checker is not None:
        for index, (row, stage, raw_index) in enumerate(zip(dense_q, dense_stage, dense_raw)):
            sample = collision_checker(row, stage)
            sample_row = {
                "sample": index,
                "raw_sample": int(raw_index),
                "stage": stage,
                "mode": sample.mode,
                "pair": sample.pair,
                "clearance_m": sample.clearance_m,
                "available": sample.available,
            }
            if raw_tcp is not None:
                sample_row["tcp_xyz"] = [float(value) for value in raw_tcp[raw_index][:3]]
            if not sample.available:
                collision_free = None
                collision_samples.append(sample_row)
                continue
            if sample.clearance_m is not None:
                min_clearance = sample.clearance_m if min_clearance is None else min(min_clearance, sample.clearance_m)
                current = frame_clearance[raw_index]
                frame_clearance[raw_index] = sample.clearance_m if current is None else min(current, sample.clearance_m)
            if sample.colliding:
                collision_free = False
                collision_samples.append(sample_row)
    else:
        collision_free = None

    delta_q = np.linalg.norm(np.diff(q, axis=0), axis=1) if len(q) > 1 else np.zeros(1)
    result = {
        "ik_success": ik_success,
        "collision_free_complete_path": None if collision_free is None else bool(collision_free and ik_success),
        "position_error_m": position_error,
        "rotation_error_rad": rotation_error,
        "min_non_contact_clearance_m": min_clearance,
        "frame_clearance_m": frame_clearance,
        "joint_path_length_rad": _path_length(q),
        "tcp_path_length_m": None if raw_tcp is None else _path_length(raw_tcp[:, :3]),
        "max_joint_step_rad": float(delta_q.max(initial=0.0)),
        "p95_joint_step_rad": float(np.percentile(delta_q, 95)) if len(delta_q) else 0.0,
        "trajectory_duration_s": None,
        "max_velocity_rad_s": None,
        "max_acceleration_rad_s2": None,
        "collision_sample_count": len(dense_q),
        "collision_samples": collision_samples,
        "finite": finite,
        "within_joint_limits": within_limits,
    }
    if trajectory.time_s is not None:
        result["trajectory_duration_s"] = float(trajectory.time_s[-1] - trajectory.time_s[0])
        if len(trajectory.time_s[1:]) > 0:
            dt = np.diff(trajectory.time_s)
            if np.any(dt <= 0):
                raise ValueError("trajectory timestamps must strictly increase for velocity metrics")
            velocity = np.diff(q, axis=0) / dt[:, None]
            result["max_velocity_rad_s"] = float(np.max(np.abs(velocity)))
            if len(velocity) > 1:
                acceleration = np.diff(velocity, axis=0) / dt[1:, None]
                result["max_acceleration_rad_s2"] = float(np.max(np.abs(acceleration)))
    return result
