"""Real A7 SDK baseline checks; run on Spark with the A7 venv."""

import importlib.util

import numpy as np
import pytest

if importlib.util.find_spec("linkerbot_arm") is None:
    pytest.skip("A7 SDK is unavailable", allow_module_level=True)

from tools.curobo_offline.sdk_backend import SdkBaseline
from tools.curobo_offline.validator import pose_error


def test_sdk_baseline_plans_small_move_without_timestamps():
    baseline = SdkBaseline(side="right", tcp_offset_m=(0.0, 0.0, 0.0))
    start = np.asarray([0.0, -0.9, 0.0, 1.2, 0.0, 0.0, 0.0])
    start_pose = baseline.fk(start)
    target_pose = (start_pose[0], start_pose[1], start_pose[2] + 0.01, *start_pose[3:])
    trajectory = baseline.plan_segment(start, start_pose, target_pose, "pregrasp")
    assert trajectory.q.shape[1] == 7 and len(trajectory.q) >= 1
    assert trajectory.time_s is None
    assert trajectory.metadata["baseline"] == "hardware_grasp._plan"
    position_error, rotation_error = pose_error(target_pose, baseline.fk(trajectory.q[-1]))
    assert position_error <= 1e-3
    assert rotation_error <= 0.01
    assert np.allclose(baseline.fk(start), start_pose)
