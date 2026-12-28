"""Worker planning logic tests with a fake backend (no cuRobo/GPU needed)."""

import numpy as np
import pytest

from tools.curobo_offline import online_worker
from tools.curobo_offline.types import Trajectory
from tools.curobo_offline.validator import CollisionSample


class FakeBackend:
    joint_limits = ((-3.0, 3.0),) * 7
    warmup_time_s = 0.0
    side = "right"

    def __init__(self, colliding=False):
        self.colliding = colliding
        self.scenario = None

    def begin_scenario(self, scenario):
        self.scenario = scenario

    def fk(self, row):
        return tuple(float(v) for v in row[:6])

    def plan_segment(self, start, target, stage):
        goal = np.asarray(target[:6] + (0.0,), dtype=float)
        q = np.linspace(np.asarray(start, dtype=float), goal, 50)
        tcp = np.asarray([self.fk(row) for row in q])
        return Trajectory(q, None, (stage,) * len(q), "curobo", target, tcp), 0.01

    def collision_checker(self, _q, _stage):
        return CollisionSample(
            colliding=self.colliding,
            clearance_m=-0.01 if self.colliding else 0.05,
            available=True,
        )


def test_resample_thins_dense_plan_within_bound():
    q = np.linspace(np.zeros(7), np.full(7, 1.0), 1000)
    kept = online_worker.resample(q, 0.1)
    assert len(kept) < 100
    assert np.array_equal(kept[0], q[0])
    assert np.array_equal(kept[-1], q[-1])
    assert float(np.max(np.abs(np.diff(kept, axis=0)))) <= 0.1 + 1e-9


def test_resample_rejects_unbounded_raw_step():
    with pytest.raises(ValueError, match="raw plan step"):
        online_worker.resample(np.asarray([np.zeros(7), np.ones(7)]), 0.1)


def test_plan_request_chains_and_validates():
    request = {
        "start_joints": [0.0] * 7,
        "max_joint_step_rad": 0.25,
        "segments": [
            {"name": "approach", "target_pose_zyx": [0.3, 0.1, 0.3, 0, 0, 0]},
            {"name": "descend", "target_pose_zyx": [0.3, 0.1, 0.2, 0, 0, 0]},
        ],
    }
    backend = FakeBackend()
    answer = online_worker.plan_request(backend, request)
    assert answer["ok"] is True
    assert backend.scenario is not None
    assert backend.scenario.segments[1].name == "descend"
    approach, descend = answer["segments"]["approach"], answer["segments"]["descend"]
    assert approach["metrics"]["ik_success"] is True
    assert approach["metrics"]["collision_free_complete_path"] is True
    assert approach["q"][-1] == descend["q"][0]
    bound = online_worker.RESAMPLE_STEP_CAP_RAD
    for segment in (approach, descend):
        steps = np.abs(np.diff(np.asarray(segment["q"]), axis=0))
        assert float(steps.max()) <= bound + 1e-9
        assert len(segment["q"]) < 50


def test_plan_request_rejects_collision():
    request = {
        "start_joints": [0.0] * 7,
        "segments": [{"name": "approach", "target_pose_zyx": [0.3, 0.1, 0.3, 0, 0, 0]}],
    }
    with pytest.raises(RuntimeError, match="rejected by validation"):
        online_worker.plan_request(FakeBackend(colliding=True), request)


def test_plan_request_validates_inputs():
    with pytest.raises(ValueError, match="seven finite"):
        online_worker.plan_request(FakeBackend(), {"start_joints": [0.0] * 6, "segments": [{}]})
    with pytest.raises(ValueError, match="segments"):
        online_worker.plan_request(FakeBackend(), {"start_joints": [0.0] * 7, "segments": []})