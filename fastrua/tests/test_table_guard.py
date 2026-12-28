import numpy as np
import pytest

from rua_harness.real.linkerbot_a7.table_guard import GuardRefused, TableGuard

CONFIG = {
    "table_guard": {"enabled": True, "table_z_m": 0.0, "clearance_m": 0.005, "tool_radius_m": 0.09},
    "workspace_box": {"x": [0.2, 0.65], "y": [-0.1, 0.55], "z": [0.02, 0.6]},
}


def _pose(x, y, z):
    T = np.eye(4)
    T[:3, 3] = [x, y, z]
    return T


def test_safe_point_passes():
    TableGuard(CONFIG).check_pose(_pose(0.4, 0.2, 0.3))


def test_floor_refuses():
    guard = TableGuard(CONFIG)
    with pytest.raises(GuardRefused, match="floor"):
        guard.check_pose(_pose(0.4, 0.2, 0.05))  # below 0.095 envelope floor


def test_box_refuses():
    guard = TableGuard(CONFIG)
    with pytest.raises(GuardRefused, match="workspace box"):
        guard.check_pose(_pose(0.7, 0.2, 0.3))


def test_path_midpoint_crossing_refused():
    guard = TableGuard(CONFIG)
    path = [_pose(0.4, 0.2, 0.3), _pose(0.4, 0.2, 0.05), _pose(0.4, 0.3, 0.3)]
    with pytest.raises(GuardRefused, match=r"path\[1\]"):
        guard.check_path(path)


def test_disabled_guard_passes_everything():
    config = {**CONFIG, "table_guard": {**CONFIG["table_guard"], "enabled": False}}
    TableGuard(config).check_pose(_pose(0.0, 0.0, -1.0))


def test_missing_axis_refused():
    config = {**CONFIG, "workspace_box": {"x": [0.2, 0.65], "y": [-0.1, 0.55]}}
    with pytest.raises(ValueError, match="missing axis"):
        TableGuard(config)