import math

import numpy as np
import pytest

from rua_harness.real.linkerbot_a7 import pose_bridge as pb


CASES = [
    (90.0, 0.0, 0.0),    # top-down, fingers along Y
    (90.0, 90.0, 0.0),   # top-down, fingers along X
    (0.0, 0.0, 0.0),     # horizontal forward
    (45.0, -30.0, 10.0),
    (89.9, 179.0, -5.0),
]


@pytest.mark.parametrize("pitch,yaw,roll", CASES)
def test_franka_sdk_roundtrip(pitch, yaw, roll):
    T_tcp = pb.tcp_pose([0.4, 0.1, 0.3], pitch, yaw, roll)
    T_flange_tcp = np.eye(4)
    T_flange_tcp[:3, 3] = [0.0, 0.0, 0.15]
    pose6 = pb.sdk_pose_from_tcp(T_tcp, T_flange_tcp)
    back = pb.tcp_from_sdk_pose(pose6, T_flange_tcp)
    assert np.allclose(back, T_tcp, atol=1e-9)


@pytest.mark.parametrize("pitch,yaw,roll", CASES)
def test_angles_roundtrip(pitch, yaw, roll):
    R = pb.rotation_from_angles(pitch, yaw, roll)
    p2, y2, r2 = pb.angles_from_rotation(R)
    R2 = pb.rotation_from_angles(p2, y2, r2)
    assert np.allclose(R, R2, atol=1e-9)


def test_top_down_convention():
    # pitch=90 => approach column points straight down (-Z)
    R = pb.rotation_from_angles(90.0, 0.0, 0.0)
    assert np.allclose(R[:, 0], [0.0, 0.0, -1.0], atol=1e-9)
    # yaw=90 at pitch=90 => finger_line along X
    R = pb.rotation_from_angles(90.0, 90.0, 0.0)
    assert np.allclose(abs(R[:, 1]), [1.0, 0.0, 0.0], atol=1e-9)


def test_consistency_with_palm_to_sdk_tcp_pose():
    import plan_pipe_grasp as p

    T_flange_palm = p.flange_to_palm_transform("left")
    T_base_palm = pb.tcp_pose([0.35, 0.2, 0.15], 90.0, 20.0, 0.0)
    expected = p.pose_matrix_to_zyx(p.palm_to_sdk_tcp_pose(T_base_palm, "left"))
    actual = pb.sdk_pose_from_tcp(T_base_palm, T_flange_palm)
    assert np.allclose(actual, expected, atol=1e-9)


def test_path_waypoints_endpoints_and_step():
    T0 = pb.tcp_pose([0.3, 0.0, 0.3], 90.0, 0.0, 0.0)
    T1 = pb.tcp_pose([0.4, 0.1, 0.2], 90.0, 40.0, 0.0)
    wps = pb.path_waypoints(T0, T1, max_step_m=0.03, max_step_deg=5.0)
    assert np.allclose(wps[-1], T1, atol=1e-9)
    prev = T0
    for T in wps:
        assert np.linalg.norm(T[:3, 3] - prev[:3, 3]) <= 0.03 + 1e-9
        prev = T
    assert len(wps) >= math.ceil(40.0 / 5.0)


def test_path_waypoints_zero_motion():
    T = pb.tcp_pose([0.3, 0.0, 0.3], 90.0, 0.0, 0.0)
    wps = pb.path_waypoints(T, T)
    assert len(wps) == 1
    assert np.allclose(wps[0], T)