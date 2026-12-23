"""SDK baseline that mirrors HardwareBackend._plan exactly."""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .types import Scenario, Trajectory
from .validator import pose_error


class SdkBaseline:
    def __init__(self, *, side: str, tcp_offset_m: tuple[float, float, float], model=None, pose_cls=None):
        if model is None or pose_cls is None:
            from workspace_sdk import use_sdk

            use_sdk("arm")
            from linkerbot_arm.arm.kinetix import ArmKinetix
            from linkerbot_arm import Pose

            if model is None:
                model = ArmKinetix.from_builtin("a7", side, tcp_offset=list(tcp_offset_m), world_frame="urdf")
            if pose_cls is None:
                pose_cls = Pose
        self.model = model
        self.Pose = pose_cls
        self.limits = tuple(tuple(float(v) for v in pair) for pair in self.model.get_joint_limits())

    def fk(self, joints: np.ndarray) -> tuple[float, ...]:
        return tuple(float(v) for v in self.model.forward_kinematics(list(map(float, joints))).to_list())

    @staticmethod
    def _rotation_error(a, b) -> float:
        return pose_error(a, b)[1]

    def plan_segment(self, start_joints: np.ndarray, start_pose: tuple[float, ...], target_pose: tuple[float, ...], stage: str) -> Trajectory:
        distance = math.dist(start_pose[:3], target_pose[:3])
        angle = self._rotation_error(start_pose, target_pose)
        count = max(1, math.ceil(distance / 0.012), math.ceil(angle / 0.08))
        rotations = Rotation.from_euler("zyx", [start_pose[3:][::-1], target_pose[3:][::-1]])
        interpolate = Slerp([0, 1], rotations)
        previous_joints = np.asarray(start_joints, dtype=float)
        previous_pose = tuple(start_pose)
        result = []
        tcp_poses = []
        for index in range(1, count + 1):
            t = index / count
            position = tuple((1 - t) * a + t * b for a, b in zip(start_pose[:3], target_pose[:3]))
            pose = position + tuple(interpolate(t).as_euler("zyx")[::-1])
            solution = np.asarray(self.model.inverse_kinematics(self.Pose.from_list(list(pose)), current_angles=previous_joints.tolist()), dtype=float)
            if len(solution) != 7 or not np.isfinite(solution).all():
                raise RuntimeError("SDK IK returned an invalid seven-joint solution")
            actual = self.fk(solution)
            if any(value < low - 1e-6 or value > high + 1e-6 for value, (low, high) in zip(solution, self.limits)):
                raise RuntimeError("SDK IK returned a joint-limit violation")
            position_error, rotation_error = pose_error(pose, actual)
            if max(abs(a - b) for a, b in zip(previous_joints, solution)) > 0.25:
                raise RuntimeError("SDK IK branch jump or inaccurate FK along grasp path")
            if position_error > 0.001 or rotation_error > 0.01:
                raise RuntimeError("SDK IK branch jump or inaccurate FK along grasp path")
            result.append(solution)
            tcp_poses.append(actual)
            previous_joints = solution
            previous_pose = actual
        return Trajectory(np.asarray(result), None, tuple(stage for _ in result), "sdk", target_pose, np.asarray(tcp_poses), {"baseline": "hardware_grasp._plan"})

    def plan_scenario(self, scenario: Scenario) -> dict[str, Trajectory]:
        current = np.asarray(scenario.start_joints, dtype=float)
        current_pose = self.fk(current)
        output = {}
        for segment in scenario.segments:
            plan = self.plan_segment(current, current_pose, segment.target_pose_zyx, segment.name)
            output[segment.name] = plan
            current = plan.q[-1]
            current_pose = self.fk(current)
        return output


IK_SEED_ATTEMPTS = 8


def _candidate_seeds(primary, limits, count=IK_SEED_ATTEMPTS):
    """Primary seed + zero + middle + fixed random sequence, at most count."""
    seeds = [
        [float(v) for v in primary],
        [0.0] * 7,
        [(float(low) + float(high)) / 2.0 for low, high in limits],
    ]
    rng = random.Random(0)
    while len(seeds) < count:
        seeds.append([rng.uniform(float(low), float(high)) for low, high in limits])
    return seeds[:count]


def split_joint_path(q_start, q_goal, max_step):
    """Linear joint-space waypoints; each adjacent step is <= max_step rad."""
    a = np.asarray(q_start, dtype=float)
    b = np.asarray(q_goal, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("joint waypoint vectors must have the same 1-D shape")
    if not math.isfinite(max_step) or max_step <= 0:
        raise ValueError("max_step must be finite and positive")
    count = max(1, int(math.ceil(float(np.max(np.abs(b - a))) / max_step)))
    return [((1.0 - index / count) * a + (index / count) * b).tolist() for index in range(1, count + 1)]


class SdkFlowBaseline:
    """Mirror grasp_pipe.py: goto._solve_ik multi-seed IK + joint-space split."""

    def __init__(self, *, side: str, tcp_offset_m: tuple[float, float, float], model=None, pose_cls=None, max_joint_delta: float = 0.2):
        if model is None or pose_cls is None:
            from workspace_sdk import use_sdk

            use_sdk("arm")
            from linkerbot_arm.arm.kinetix import ArmKinetix
            from linkerbot_arm import Pose

            if model is None:
                model = ArmKinetix.from_builtin("a7", side, tcp_offset=list(tcp_offset_m), world_frame="urdf")
            if pose_cls is None:
                pose_cls = Pose
        self.model = model
        self.Pose = pose_cls
        self.max_joint_delta = float(max_joint_delta)
        self.limits = tuple(tuple(float(v) for v in pair) for pair in self.model.get_joint_limits())

    def fk(self, joints: np.ndarray) -> tuple[float, ...]:
        return tuple(float(v) for v in self.model.forward_kinematics(list(map(float, joints))).to_list())

    def _solve_ik(self, target_pose, primary, current_angles):
        target = self.Pose.from_list(list(target_pose))
        best = None
        for index, seed in enumerate(_candidate_seeds(primary, self.limits)):
            try:
                joints = self.model.inverse_kinematics(target, current_angles=seed)
            except Exception:
                continue
            solution = np.asarray(joints, dtype=float)
            if solution.shape != (7,) or not np.isfinite(solution).all():
                continue
            position_error, rotation_error = pose_error(target_pose, self.fk(solution))
            if position_error > 1e-3 or rotation_error > 0.01:
                continue
            movement = max(abs(float(a) - float(b)) for a, b in zip(solution, current_angles))
            if best is None or movement < best[0]:
                best = (movement, solution, position_error, rotation_error, index)
        if best is None:
            raise RuntimeError("SDK multi-seed IK failed")
        return best[1]

    def plan_segment(self, start_joints, target_pose, stage):
        current = np.asarray(start_joints, dtype=float)
        q_goal = self._solve_ik(target_pose, current, current)
        waypoints = split_joint_path(current, q_goal, self.max_joint_delta)
        q = np.asarray(waypoints, dtype=float)
        tcp_poses = np.asarray([self.fk(row) for row in q], dtype=float)
        return Trajectory(q, None, tuple(stage for _ in q), "sdk", target_pose, tcp_poses, {"baseline": "grasp_pipe.multi_seed_split"})

    def plan_scenario(self, scenario: Scenario) -> dict[str, Trajectory]:
        current = np.asarray(scenario.start_joints, dtype=float)
        output = {}
        for segment in scenario.segments:
            plan = self.plan_segment(current, segment.target_pose_zyx, segment.name)
            output[segment.name] = plan
            current = plan.q[-1]
        return output
