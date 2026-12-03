"""Read-only A7 reachability checks for transformed TCP candidates."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from collections.abc import Sequence

from .geometry import sdk_euler_to_rotation


@dataclass(frozen=True)
class IKCheck:
    reachable: bool
    reason: str
    max_joint_delta_rad: float | None = None
    position_error_m: float | None = None
    rotation_error_rad: float | None = None


def _rotation_error(target: Sequence[float], actual: Sequence[float]) -> float:
    a = sdk_euler_to_rotation(*target[3:6])
    b = sdk_euler_to_rotation(*actual[3:6])
    trace = sum(a[row][col] * b[row][col] for row in range(3) for col in range(3))
    return math.acos(max(-1.0, min(1.0, (trace - 1.0) / 2.0)))


def _seeds(current: Sequence[float], limits: Sequence[Sequence[float]]) -> list[list[float]]:
    seeds = [list(current), [0.0] * len(current), [(low + high) / 2.0 for low, high in limits]]
    rng = random.Random(0)
    while len(seeds) < 8:
        seeds.append([rng.uniform(low, high) for low, high in limits])
    return seeds


def check_ik(
    arm,
    target_pose: Sequence[float],
    *,
    max_joint_delta_rad: float = 0.5,
    position_tolerance_m: float = 0.001,
    rotation_tolerance_rad: float = 0.01,
    pose_factory=None,
) -> IKCheck:
    """Solve and verify a target using current feedback; never issue motion commands."""
    if len(target_pose) != 6 or not all(math.isfinite(float(value)) for value in target_pose):
        return IKCheck(False, "invalid_target_pose")
    if (not math.isfinite(max_joint_delta_rad) or max_joint_delta_rad <= 0
            or not math.isfinite(position_tolerance_m) or position_tolerance_m <= 0
            or not math.isfinite(rotation_tolerance_rad) or rotation_tolerance_rad <= 0):
        return IKCheck(False, "invalid_check_tolerances")

    try:
        current = [float(value) for value in arm.get_angles()]
        limits = [tuple(float(value) for value in limit) for limit in arm.get_joint_limits()]
    except (TypeError, ValueError):
        return IKCheck(False, "invalid_joint_feedback_or_limits")
    if (len(current) != 7 or len(limits) != 7
            or not all(math.isfinite(value) for value in current)
            or any(len(limit) != 2 or not all(math.isfinite(value) for value in limit)
                   or limit[0] >= limit[1] for limit in limits)):
        return IKCheck(False, "invalid_joint_feedback_or_limits")

    sdk_target = pose_factory(list(target_pose)) if pose_factory else list(target_pose)
    best = None
    for seed_index, seed in enumerate(_seeds(current, limits)):
        try:
            solution = [float(value) for value in arm.inverse_kinematics(
                sdk_target, current_angles=seed
            )]
            if (len(solution) != 7 or not all(math.isfinite(value) for value in solution)
                    or any(value < limit[0] - 1e-6 or value > limit[1] + 1e-6
                           for value, limit in zip(solution, limits))):
                continue
            actual = [float(value) for value in arm.forward_kinematics(solution).to_list()]
        except Exception:  # Different seeds may converge from different configurations.
            continue
        if len(actual) != 6 or not all(math.isfinite(value) for value in actual):
            continue
        position_error = math.dist(target_pose[:3], actual[:3])
        rotation_error = _rotation_error(target_pose, actual)
        delta = max(abs(goal - present) for goal, present in zip(solution, current))
        if position_error > position_tolerance_m or rotation_error > rotation_tolerance_rad:
            continue
        candidate = (delta, seed_index, position_error, rotation_error)
        if best is None or candidate[0] < best[0]:
            best = candidate

    if best is None:
        return IKCheck(False, "ik_failed_or_fk_validation_failed")
    delta, _, position_error, rotation_error = best
    if delta > max_joint_delta_rad:
        return IKCheck(
            False,
            "joint_delta_over_limit",
            delta,
            position_error,
            rotation_error,
        )
    return IKCheck(True, "ik_ok_motion_disabled", delta, position_error, rotation_error)
