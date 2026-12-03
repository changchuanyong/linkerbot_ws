"""Geometry helpers for the fdpose-to-A7 pose bridge."""

from __future__ import annotations

import math
from collections.abc import Sequence

Matrix4 = tuple[tuple[float, float, float, float], ...]


def validate_transform(values: Sequence[float], *, name: str = "transform") -> Matrix4:
    """Validate a row-major homogeneous transform in metres."""
    if len(values) != 16:
        raise ValueError(f"{name} must contain 16 row-major values")
    numbers = tuple(float(value) for value in values)
    if not all(math.isfinite(value) for value in numbers):
        raise ValueError(f"{name} contains a non-finite value")
    rows = tuple(tuple(numbers[row * 4 + col] for col in range(4)) for row in range(4))
    if any(abs(rows[3][col] - expected) > 1e-6
           for col, expected in enumerate((0.0, 0.0, 0.0, 1.0))):
        raise ValueError(f"{name} must have last row [0, 0, 0, 1]")
    rotation = tuple(tuple(rows[row][col] for col in range(3)) for row in range(3))
    for row in range(3):
        for col in range(3):
            dot = sum(rotation[k][row] * rotation[k][col] for k in range(3))
            if abs(dot - (1.0 if row == col else 0.0)) > 1e-3:
                raise ValueError(f"{name} rotation must be orthonormal")
    determinant = (
        rotation[0][0] * (rotation[1][1] * rotation[2][2] - rotation[1][2] * rotation[2][1])
        - rotation[0][1] * (rotation[1][0] * rotation[2][2] - rotation[1][2] * rotation[2][0])
        + rotation[0][2] * (rotation[1][0] * rotation[2][1] - rotation[1][1] * rotation[2][0])
    )
    if abs(determinant - 1.0) > 1e-3:
        raise ValueError(f"{name} rotation determinant must be +1")
    return rows  # type: ignore[return-value]


def multiply(a: Matrix4, b: Matrix4) -> Matrix4:
    return tuple(
        tuple(sum(a[row][k] * b[k][col] for k in range(4)) for col in range(4))
        for row in range(4)
    )  # type: ignore[return-value]


def pose_to_transform(position: Sequence[float], quaternion_xyzw: Sequence[float]) -> Matrix4:
    if len(position) != 3 or len(quaternion_xyzw) != 4:
        raise ValueError("pose must have three position and four quaternion values")
    px, py, pz = (float(value) for value in position)
    qx, qy, qz, qw = (float(value) for value in quaternion_xyzw)
    if not all(math.isfinite(value) for value in (px, py, pz, qx, qy, qz, qw)):
        raise ValueError("pose contains a non-finite value")
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-12:
        raise ValueError("pose quaternion has zero length")
    qx, qy, qz, qw = (value / norm for value in (qx, qy, qz, qw))
    return (
        (1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw), px),
        (2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw), py),
        (2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy), pz),
        (0.0, 0.0, 0.0, 1.0),
    )


def transform_to_pose(transform: Matrix4) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """Return translation and normalized xyzw quaternion."""
    r = transform
    trace = r[0][0] + r[1][1] + r[2][2]
    if trace > 0:
        scale = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * scale
        qx = (r[2][1] - r[1][2]) / scale
        qy = (r[0][2] - r[2][0]) / scale
        qz = (r[1][0] - r[0][1]) / scale
    elif r[0][0] > r[1][1] and r[0][0] > r[2][2]:
        scale = math.sqrt(max(1.0 + r[0][0] - r[1][1] - r[2][2], 0.0)) * 2.0
        qx = 0.25 * scale
        qy = (r[0][1] + r[1][0]) / scale
        qz = (r[0][2] + r[2][0]) / scale
        qw = (r[2][1] - r[1][2]) / scale
    elif r[1][1] > r[2][2]:
        scale = math.sqrt(max(1.0 + r[1][1] - r[0][0] - r[2][2], 0.0)) * 2.0
        qx = (r[0][1] + r[1][0]) / scale
        qy = 0.25 * scale
        qz = (r[1][2] + r[2][1]) / scale
        qw = (r[0][2] - r[2][0]) / scale
    else:
        scale = math.sqrt(max(1.0 + r[2][2] - r[0][0] - r[1][1], 0.0)) * 2.0
        qx = (r[0][2] + r[2][0]) / scale
        qy = (r[1][2] + r[2][1]) / scale
        qz = 0.25 * scale
        qw = (r[1][0] - r[0][1]) / scale
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-12:
        raise ValueError("transform rotation cannot be converted to a quaternion")
    quaternion = (qx / norm, qy / norm, qz / norm, qw / norm)
    position = (r[0][3], r[1][3], r[2][3])
    return position, quaternion


def sdk_euler_to_rotation(rx: float, ry: float, rz: float) -> tuple[tuple[float, ...], ...]:
    """Return the rotation used by the A7 SDK's Pose(rx, ry, rz) fields.

    The SDK reconstructs orientation with scipy ``Rotation.from_euler(
    "zyx", [rz, ry, rx])`` (lowercase sequence). Keep this convention
    explicit; it differs from the common ``Rz(rz) @ Ry(ry) @ Rx(rx)``
    interpretation of roll-pitch-yaw.
    """
    ca, sa = math.cos(rx), math.sin(rx)
    cb, sb = math.cos(ry), math.sin(ry)
    cc, sc = math.cos(rz), math.sin(rz)
    return (
        (cb * cc, -cb * sc, sb),
        (ca * sc + sa * sb * cc, ca * cc - sa * sb * sc, -sa * cb),
        (sa * sc - ca * sb * cc, sa * cc + ca * sb * sc, ca * cb),
    )


def quaternion_to_zyx_euler(quaternion_xyzw: Sequence[float]) -> tuple[float, float, float]:
    """Convert xyzw quaternion to A7 SDK Pose fields ``(rx, ry, rz)``.

    This matches the pinned SDK's lowercase ``Rotation.as_euler("zyx")``
    convention, rather than assuming conventional roll-pitch-yaw ordering.
    """
    rotation = pose_to_transform((0.0, 0.0, 0.0), quaternion_xyzw)
    pitch = math.asin(max(-1.0, min(1.0, rotation[0][2])))
    if abs(math.cos(pitch)) > 1e-8:
        roll_x = math.atan2(-rotation[1][2], rotation[2][2])
        yaw_z = math.atan2(-rotation[0][1], rotation[0][0])
    else:
        # At gimbal lock choose rx=0, matching scipy's third-angle policy.
        roll_x = 0.0
        yaw_z = math.atan2(rotation[1][0], rotation[1][1])
    return roll_x, pitch, yaw_z


def candidate_tcp_transform(
    base_from_camera: Matrix4,
    camera_from_target: Matrix4,
    target_from_tcp: Matrix4,
) -> Matrix4:
    """Compose T_base_tcp = T_base_camera @ T_camera_target @ T_target_tcp."""
    return multiply(multiply(base_from_camera, camera_from_target), target_from_tcp)
