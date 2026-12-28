"""Pose conversion between the Fast-RUA tool contract and the A7 SDK.

Fast-RUA (benches/pose.py): degrees, R = Rz(yaw) @ Ry(pitch) @ Rx(roll);
columns [approach, finger_line, approach x finger_line]; pitch=90 points
straight down (-Z). A7 SDK: meters/radians, extrinsic lowercase zyx,
R = Rx(rx) @ Ry(ry) @ Rz(rz), URDF base frame. Conversions always go through
rotation matrices, never by copying Euler angles across conventions.
"""
from __future__ import annotations

import math

import numpy as np

from . import _workspace


def _tools():
    try:
        root = _workspace.find_workspace_root()
    except FileNotFoundError:
        return None
    return _workspace.ensure_tools(root)


def rotation_from_angles(pitch_deg: float, yaw_deg: float, roll_deg: float) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_euler("xyz", [roll_deg, pitch_deg, yaw_deg], degrees=True).as_matrix()


def angles_from_rotation(R) -> tuple[float, float, float]:
    """Return (pitch, yaw, roll) in degrees for a Fast-RUA tool rotation."""
    from scipy.spatial.transform import Rotation

    roll, pitch, yaw = Rotation.from_matrix(np.asarray(R, dtype=float)).as_euler("xyz", degrees=True)
    return float(pitch), float(yaw), float(roll)


def tcp_pose(xyz, pitch_deg: float, yaw_deg: float, roll_deg: float) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rotation_from_angles(pitch_deg, yaw_deg, roll_deg)
    T[:3, 3] = np.asarray(xyz, dtype=float).reshape(3)
    return T


def sdk_pose_from_tcp(T_base_tcp, T_flange_tcp) -> list[float]:
    """TCP target -> SDK [x, y, z, rx, ry, rz] for the A7 last link."""
    _tools()
    import plan_pipe_grasp

    T_base_tcp = np.asarray(T_base_tcp, dtype=float)
    T_flange_tcp = np.asarray(T_flange_tcp, dtype=float)
    T_base_flange = T_base_tcp @ np.linalg.inv(T_flange_tcp)
    return plan_pipe_grasp.pose_matrix_to_zyx(T_base_flange)


def tcp_from_sdk_pose(pose6, T_flange_tcp) -> np.ndarray:
    """SDK [x, y, z, rx, ry, rz] of the last link -> TCP transform."""
    _tools()
    import goto_pose

    x, y, z, rx, ry, rz = (float(v) for v in pose6)
    T = np.eye(4)
    T[:3, :3] = goto_pose._zyx_matrix(rx, ry, rz)
    T[:3, 3] = [x, y, z]
    return T @ np.asarray(T_flange_tcp, dtype=float)


def path_waypoints(T_start, T_goal, *, max_step_m: float = 0.03,
                   max_step_deg: float = 5.0) -> list[np.ndarray]:
    """Interpolated TCP waypoints from start (excluded) to goal (included)."""
    from scipy.spatial.transform import Rotation, Slerp

    T_start = np.asarray(T_start, dtype=float)
    T_goal = np.asarray(T_goal, dtype=float)
    p0, p1 = T_start[:3, 3], T_goal[:3, 3]
    distance = float(np.linalg.norm(p1 - p0))
    R0 = Rotation.from_matrix(T_start[:3, :3])
    R1 = Rotation.from_matrix(T_goal[:3, :3])
    angle_deg = float((R0.inv() * R1).magnitude()) * 180.0 / math.pi
    steps = max(1, math.ceil(distance / max_step_m), math.ceil(angle_deg / max_step_deg))
    slerp = Slerp([0.0, 1.0], Rotation.concatenate([R0, R1]))
    waypoints = []
    for i in range(1, steps + 1):
        t = i / steps
        T = np.eye(4)
        T[:3, :3] = slerp([t]).as_matrix()[0]
        T[:3, 3] = p0 + t * (p1 - p0)
        waypoints.append(T)
    return waypoints