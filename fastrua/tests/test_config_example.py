import json
from pathlib import Path

import numpy as np
import pytest

EXAMPLE = Path(__file__).resolve().parents[1] / "harness" / "config" / "linkerbot_a7.example.json"


@pytest.fixture(scope="module")
def config():
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


def test_required_sections(config):
    for key in ("robot", "tcp", "cameras", "table_guard", "workspace_box", "gripper",
                "calibration_review", "motion_speed_m_s", "max_speed_m_s"):
        assert key in config


def test_transforms_are_rigid(config):
    for key in ("T_palm_tcp", "T_flange_tcp"):
        T = np.asarray(config["tcp"][key], dtype=float)
        assert T.shape == (4, 4)
        assert np.allclose(T[3], [0, 0, 0, 1])
        R = T[:3, :3]
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-6)
        assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-6)
    cam = config["cameras"][0]
    T = np.asarray(cam["transform"], dtype=float)
    assert T.shape == (4, 4)
    assert cam["transform_name"] == "T_base_camera"


def test_flange_tcp_matches_official_mount(config):
    import plan_pipe_grasp as p

    expected = p.flange_to_palm_transform("left")  # T_palm_tcp identity placeholder
    assert np.allclose(np.asarray(config["tcp"]["T_flange_tcp"]), expected, atol=1e-9)


def test_speed_limits_sane(config):
    assert 0 < config["motion_speed_m_s"] <= config["max_speed_m_s"] <= 0.15
    assert 0 < config["max_joint_delta_rad"] <= 0.3
    assert config["gripper"]["close_percent"] == [40, 7, 0, 0, 0, 0]


def test_calibration_gate_defaults_closed(config):
    assert config["calibration_review"]["status"] != "validated"


def test_left_arm_only(config):
    assert config["robot"]["side"] == "left"
    assert config["cameras"][0]["name"] == "over_shoulder"