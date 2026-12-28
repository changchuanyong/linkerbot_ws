"""CuRobo-dependent offline checks; run on Spark with the GPU venv.

The file uses pytest-style functions and can also run directly with the GPU venv
(which has no pytest installed): ``python tools/tests/test_curobo_offline_spark.py``.
"""

import importlib.util
from pathlib import Path

import numpy as np

HAS_CUROBO = importlib.util.find_spec("curobo") is not None
try:
    import pytest
except ImportError:
    pytest = None
if pytest is not None and not HAS_CUROBO:
    pytest.skip("CuRobo is unavailable", allow_module_level=True)

from tools.curobo_offline.curobo_backend import CuroboBackend
from tools.curobo_offline.model import default_assets
from tools.curobo_offline.types import Scenario, Segment, Trajectory
from tools.curobo_offline.validator import validate_trajectory


def _backend():
    return CuroboBackend(assets=default_assets(Path.cwd()), tcp_offset_m=(0.0, 0.0, 0.0), device="cuda")


def _clear_scenario():
    return Scenario(
        scenario_id="spark_clear", source="test", side="right", tcp_offset_m=(0.0, 0.0, 0.0),
        start_joints=(0.0, -0.9, 0.0, 1.2, 0.0, 0.0, 0.0),
        segments=(
            Segment("pregrasp", (0.2323, -0.4394, 1.024, -0.9, -1.2, 0.0)),
            Segment("contact", (0.2323, -0.4394, 1.009, -0.9, -1.2, 0.0)),
            Segment("lift", (0.2323, -0.4394, 1.064, -0.9, -1.2, 0.0)),
        ),
    )


def _phase_scenario():
    return Scenario(
        scenario_id="phase", source="test", side="right", tcp_offset_m=(0.0, 0.0, 0.0),
        start_joints=(0.0, -0.9, 0.0, 1.2, 0.0, 0.0, 0.0),
        segments=(
            Segment("pregrasp", (0.4085, -0.2238, 0.9813, 1.9813, -0.9979, -1.4104)),
            Segment("contact", (0.4085, -0.2238, 0.9313, 1.9813, -0.9979, -1.4104)),
            Segment("lift", (0.4085, -0.2238, 0.9813, 1.9813, -0.9979, -1.4104)),
        ),
    )


def test_curobo_planning_time_excludes_warmup():
    backend = _backend()
    try:
        assert backend.warmup_time_s > 0.0
        assert backend.total_spheres > 0
        plans, planning_time = backend.plan_scenario(_clear_scenario())
        assert planning_time > 0.0
        assert planning_time < backend.warmup_time_s
        assert backend.last_gpu_memory["gpu_memory_peak_allocated_bytes"] > 0
        for plan in plans.values():
            assert plan.time_s is not None and len(plan.time_s) == len(plan.q)
            assert plan.time_s[-1] > plan.time_s[0]
    finally:
        backend.close()


def test_curobo_three_phase_clearance_and_validation():
    backend = _backend()
    try:
        q_grasp = np.asarray([0.9456, -0.2303, -1.8586, 0.3219, -0.9775, 0.7943, -0.7131])
        scenario = _phase_scenario()
        backend.begin_scenario(scenario)
        pregrasp = backend.collision_checker(q_grasp, "pregrasp")
        contact = backend.collision_checker(q_grasp, "contact")
        lift = backend.collision_checker(q_grasp, "lift")
        assert pregrasp.colliding and pregrasp.pair == "O6_Envelope_Link-dn110_pipe"
        assert not contact.colliding and contact.clearance_m > 0.0
        assert contact.mode == "dn110_world_object_allowed_tool_contact"
        assert not lift.colliding and lift.clearance_m > 0.0
        assert lift.mode == "dn110_attached_to_tcp"
        trajectory = Trajectory(
            np.asarray([q_grasp, q_grasp]), None, ("contact", "lift"), "curobo",
            (0.4085, -0.2238, 0.9313, 1.9813, -0.9979, -1.4104),
        )
        metrics = validate_trajectory(
            trajectory,
            target_pose_zyx=(0.4085, -0.2238, 0.9313, 1.9813, -0.9979, -1.4104),
            fk=backend.fk, collision_checker=backend.collision_checker,
            joint_limits=backend.joint_limits,
        )
        assert metrics["ik_success"] is True
        assert metrics["collision_free_complete_path"] is True
        assert metrics["min_non_contact_clearance_m"] > 0.0
        assert len(metrics["frame_clearance_m"]) == 2
    finally:
        backend.close()


if __name__ == "__main__":
    if not HAS_CUROBO:
        print("SKIP CuRobo is unavailable")
        raise SystemExit(0)
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print("PASS", test.__name__)
