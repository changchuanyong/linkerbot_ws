"""Pure-Python regression tests for the offline A/B tool."""

import csv
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from tools import curobo_viz
from tools.curobo_offline.curobo_backend import (
    _box_sdf,
    _obb_vs_box_clearance,
    _pose_matrix,
    evaluate_clearance,
    fixed_station_world,
)
from tools.curobo_offline.model import (
    A7_CHAIN,
    A7_COLLISION_SPHERES,
    A7_SELF_COLLISION_IGNORE,
    FIXED_STATION_PIPE_HEIGHT_M,
    FIXED_STATION_PIPE_POSE_XYZ_M,
    FIXED_STATION_PIPE_RADIUS_M,
    FIXED_STATION_TABLE_DIMS_M,
    FIXED_STATION_TABLE_POSE_XYZ_M,
    default_assets,
    prepare_robot,
)
from tools.curobo_offline.sdk_backend import SdkBaseline, SdkFlowBaseline, split_joint_path
from tools.curobo_offline.types import Scenario, Segment, Trajectory
from tools.curobo_offline.validator import (
    CollisionSample,
    densify,
    densify_with_index,
    validate_trajectory,
)
from tools.curobo_ab import (
    _backend_summary,
    _pair_category,
    _stats,
    add_random_scenarios,
    load_historical,
    write_csv,
)


class FakePose:
    def __init__(self, values):
        self.values = tuple(float(value) for value in values)

    @classmethod
    def from_list(cls, values):
        return cls(values)

    def to_list(self):
        return list(self.values)


class FakeModel:
    def __init__(self, limits=None, fail_index=None, fk_error=0.0, jump_index=None):
        self.limits = limits or tuple((-3.0, 3.0) for _ in range(7))
        self.calls = []
        self.fail_index = fail_index
        self.fk_error = fk_error
        self.jump_index = jump_index
        self.poses = {}

    def get_joint_limits(self):
        return list(self.limits)

    def inverse_kinematics(self, pose, current_angles=None):
        index = len(self.calls)
        values = tuple(float(value) for value in pose.to_list())
        self.calls.append((values, tuple(float(value) for value in (current_angles or []))))
        if index == self.fail_index:
            return [float("nan")] * 7
        joints = [values[0], values[1], values[2], values[3], values[4], values[5], 0.0]
        if index == self.jump_index:
            joints[0] += 1.0
        self.poses[tuple(joints)] = (values, self.fk_error)
        return list(joints)

    def forward_kinematics(self, joints):
        values, error = self.poses[tuple(float(value) for value in joints)]
        return FakePose((values[0] + error, *values[1:]))


def _baseline(model=None):
    return SdkBaseline(side="right", tcp_offset_m=(0.0, 0.0, 0.0), model=model or FakeModel(), pose_cls=FakePose)


def test_sdk_baseline_reproduces_straight_interpolation():
    model = FakeModel()
    trajectory = _baseline(model).plan_segment(
        np.zeros(7), (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), (0.024, 0.0, 0.0, 0.0, 0.0, 0.0), "pregrasp"
    )
    positions = [call[0][0] for call in model.calls]
    assert np.allclose(positions, [0.012, 0.024])
    assert trajectory.q.shape == (2, 7)
    assert trajectory.metadata["baseline"] == "hardware_grasp._plan"


def test_sdk_baseline_reproduces_slerp():
    model = FakeModel()
    trajectory = _baseline(model).plan_segment(
        np.zeros(7), (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0, 0.0, 0.4), "pregrasp"
    )
    rotations = [call[0][5] for call in model.calls]
    assert np.allclose(rotations, [0.08, 0.16, 0.24, 0.32, 0.4])
    assert np.allclose([call[0][0] for call in model.calls], 0.0)
    assert len(trajectory.q) == 5


def test_sdk_baseline_uses_previous_joints_as_ik_seed():
    model = FakeModel()
    start = np.asarray([0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07])
    _baseline(model).plan_segment(
        start, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), (0.024, 0.0, 0.0, 0.0, 0.0, 0.0), "pregrasp"
    )
    seeds = [call[1] for call in model.calls]
    assert np.allclose(seeds[0], start)
    assert np.allclose(seeds[1], [0.012, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])


def test_sdk_baseline_keeps_fk_limit_and_jump_checks():
    target = (0.024, 0.0, 0.0, 0.0, 0.0, 0.0)
    with pytest.raises(RuntimeError, match="inaccurate FK"):
        _baseline(FakeModel(fk_error=0.01)).plan_segment(np.zeros(7), (0.0,) * 6, target, "pregrasp")
    limits = tuple((0.0, 1.0) for _ in range(7))
    with pytest.raises(RuntimeError, match="joint-limit violation"):
        _baseline(FakeModel(limits=limits)).plan_segment(np.zeros(7), (0.0,) * 6, (2.0, 0.0, 0.0, 0.0, 0.0, 0.0), "pregrasp")
    with pytest.raises(RuntimeError, match="branch jump"):
        _baseline(FakeModel(jump_index=1)).plan_segment(np.zeros(7), (0.0,) * 6, target, "pregrasp")
    with pytest.raises(RuntimeError, match="invalid seven-joint"):
        _baseline(FakeModel(fail_index=0)).plan_segment(np.zeros(7), (0.0,) * 6, target, "pregrasp")


def test_sdk_flow_baseline_splits_joint_path_without_timestamps():
    waypoints = split_joint_path([0.0] * 7, [0.5] + [0.0] * 6, 0.2)
    assert len(waypoints) == 3
    assert np.allclose([row[0] for row in waypoints], [0.5 / 3, 1.0 / 3, 0.5])
    model = FakeModel()
    trajectory = SdkFlowBaseline(side="right", tcp_offset_m=(0.0, 0.0, 0.0), model=model, pose_cls=FakePose).plan_segment(
        np.zeros(7), (0.024, 0.0, 0.0, 0.0, 0.0, 0.0), "pregrasp"
    )
    assert trajectory.time_s is None
    assert trajectory.metadata["baseline"] == "grasp_pipe.multi_seed_split"
    assert np.allclose(trajectory.q[-1], [0.024, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])


def test_validator_keeps_missing_timing_as_null():
    trajectory = Trajectory(np.asarray([[0.0] * 7, [0.1] + [0.0] * 6]), None, ("pregrasp", "contact"), "sdk")
    metrics = validate_trajectory(
        trajectory,
        target_pose_zyx=(0.1, 0.0, 0.0, 0.0, 0.0, 0.0),
        fk=lambda q: (float(q[0]), 0.0, 0.0, 0.0, 0.0, 0.0),
        collision_checker=None,
        joint_limits=tuple((-1.0, 1.0) for _ in range(7)),
    )
    assert metrics["trajectory_duration_s"] is None
    assert metrics["max_velocity_rad_s"] is None
    assert metrics["max_acceleration_rad_s2"] is None
    assert metrics["collision_free_complete_path"] is None


def test_validator_continuity_metrics_use_raw_trajectory():
    q = np.asarray([[0.0] * 7, [0.1] + [0.0] * 6, [0.1, 0.2] + [0.0] * 5])
    trajectory = Trajectory(q, np.asarray([0.0, 0.1, 0.2]), ("pregrasp", "contact", "lift"), "curobo")
    metrics = validate_trajectory(
        trajectory,
        target_pose_zyx=(0.1, 0.2, 0.0, 0.0, 0.0, 0.0),
        fk=lambda q: (float(q[0]), float(q[1]), 0.0, 0.0, 0.0, 0.0),
        collision_checker=None,
        joint_limits=tuple((-1.0, 1.0) for _ in range(7)),
    )
    assert abs(metrics["joint_path_length_rad"] - 0.3) < 1e-9
    assert abs(metrics["tcp_path_length_m"] - 0.3) < 1e-9
    assert abs(metrics["max_joint_step_rad"] - 0.2) < 1e-9
    assert 0.1 < metrics["p95_joint_step_rad"] < 0.2
    assert abs(metrics["trajectory_duration_s"] - 0.2) < 1e-9
    assert abs(metrics["max_velocity_rad_s"] - 2.0) < 1e-9
    assert abs(metrics["max_acceleration_rad_s2"] - 20.0) < 1e-9


def test_densify_with_index_maps_samples_to_raw_frames():
    dense, raw = densify_with_index(np.asarray([[0.0] * 7, [0.05] + [0.0] * 6]), 0.01)
    assert len(dense) == 6
    assert raw.tolist() == [0, 1, 1, 1, 1, 1]
    assert np.max(np.abs(np.diff(dense, axis=0))) <= 0.0100001


def test_densify_respects_joint_step():
    dense = densify(np.asarray([[0.0] * 7, [0.025] + [0.0] * 6]), 0.01)
    assert np.max(np.abs(np.diff(dense, axis=0))) <= 0.0100001


def test_validator_collision_metrics_use_densified_trajectory():
    trajectory = Trajectory(np.asarray([[0.0] * 7, [0.05] + [0.0] * 6]), None, ("pregrasp", "contact"), "sdk")
    calls = []

    def checker(row, stage):
        calls.append((float(row[0]), stage))
        clearance = -0.01 if len(calls) == 6 else 0.02
        return CollisionSample(clearance < 0.0, clearance, "pair", "mode", True)

    metrics = validate_trajectory(
        trajectory,
        target_pose_zyx=(0.05, 0.0, 0.0, 0.0, 0.0, 0.0),
        fk=lambda q: (float(q[0]), 0.0, 0.0, 0.0, 0.0, 0.0),
        collision_checker=checker,
        joint_limits=tuple((-1.0, 1.0) for _ in range(7)),
    )
    assert metrics["collision_sample_count"] == 6
    assert metrics["collision_free_complete_path"] is False
    assert abs(metrics["min_non_contact_clearance_m"] + 0.01) < 1e-9
    assert metrics["frame_clearance_m"] == [0.02, -0.01]
    sample = metrics["collision_samples"][0]
    assert sample["sample"] == 5
    assert sample["raw_sample"] == 1
    assert sample["stage"] == "contact"
    assert sample["pair"] == "pair"
    assert sample["tcp_xyz"] == [0.05, 0.0, 0.0]
    assert calls[0][1] == "pregrasp"
    assert all(call[1] == "contact" for call in calls[1:])


def test_validator_marks_unavailable_collision_as_null():
    trajectory = Trajectory(np.asarray([[0.0] * 7]), None, ("pregrasp",), "sdk")
    metrics = validate_trajectory(
        trajectory,
        target_pose_zyx=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        fk=lambda q: (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        collision_checker=lambda row, stage: CollisionSample(False, None, "reason", "mode", False),
        joint_limits=tuple((-1.0, 1.0) for _ in range(7)),
    )
    assert metrics["collision_free_complete_path"] is None
    assert metrics["collision_samples"][0]["available"] is False


def test_pair_category_counts_four_outcomes():
    assert _pair_category({"collision_free_complete_path": True}, {"collision_free_complete_path": True}) == "both_success"
    assert _pair_category({"collision_free_complete_path": True}, {"collision_free_complete_path": False}) == "sdk_only_success"
    assert _pair_category({"collision_free_complete_path": False}, {"collision_free_complete_path": True}) == "curobo_only_success"
    assert _pair_category({"collision_free_complete_path": False}, {"collision_free_complete_path": False}) == "both_failed"
    assert _pair_category({}, {}) == "both_failed"


def test_curobo_warmup_and_planning_times_are_separate():
    rows = [
        {"status": "ok", "planning_time_s": 0.2, "warmup_time_s": 2.0},
        {"status": "ok", "planning_time_s": 0.4, "warmup_time_s": 2.0},
    ]
    summary = _backend_summary(rows, 2)
    assert summary["planning_time_s"]["count"] == 2
    assert abs(summary["planning_time_s"]["mean"] - 0.3) < 1e-9
    assert summary["warmup_time_s"]["count"] == 2
    assert abs(summary["warmup_time_s"]["mean"] - 2.0) < 1e-9
    assert _stats([]) == {"count": 0, "mean": None, "median": None, "p95": None}


def test_backend_summary_counts_rates():
    rows = [
        {"ik_success": True, "collision_free_complete_path": True, "min_non_contact_clearance_m": 0.01},
        {"ik_success": True, "collision_free_complete_path": False, "min_non_contact_clearance_m": -0.02},
        {"status": "failed", "failure_reason": "x"},
    ]
    summary = _backend_summary(rows, 3)
    assert summary["ik_success_count"] == 2
    assert abs(summary["ik_success_rate"] - 2 / 3) < 1e-9
    assert summary["collision_free_complete_path_count"] == 1
    assert summary["min_non_contact_clearance_m"]["count"] == 2


def test_default_asset_manifest_points_to_repo_assets():
    assets = default_assets(Path(__file__).resolve().parents[2])
    assert assets.arm_urdf.name == "a7__right.urdf"
    assert assets.hand_urdf.name == "linkerhand_o6_right.urdf"


def test_prepare_robot_adds_fixed_o6_and_tcp():
    assets = default_assets(Path(__file__).resolve().parents[2])
    prepared = prepare_robot(assets)
    try:
        text = prepared.urdf_path.read_text(encoding="utf-8")
        assert "O6_Envelope_Link" in text
        assert "A7_TCP" in text
        assert "R7_to_O6_Envelope" in text
    finally:
        prepared.close()


def test_prepare_robot_writes_sphere_model_for_collision_links():
    assets = default_assets(Path(__file__).resolve().parents[2])
    prepared = prepare_robot(assets)
    try:
        yaml_text = prepared.sphere_path.read_text(encoding="utf-8")
        assert yaml_text.startswith("collision_spheres:")
        assert prepared.collision_link_names == tuple(A7_COLLISION_SPHERES["right"])
        for link, entries in A7_COLLISION_SPHERES["right"].items():
            assert f"  {link}:" in yaml_text
            assert len(entries) > 0
            for _, radius in entries:
                assert radius > 0.0
        assert prepared.self_collision_ignore == A7_SELF_COLLISION_IGNORE["right"]
        links = set(prepared.collision_link_names)
        for link, ignored in prepared.self_collision_ignore.items():
            assert link in links
            assert set(ignored) <= links
            assert link not in ignored
        for index, link in enumerate(A7_CHAIN[:-2]):
            assert A7_CHAIN[index + 1] in prepared.self_collision_ignore[link]
            assert A7_CHAIN[index + 2] in prepared.self_collision_ignore[link]
    finally:
        prepared.close()


def test_prepare_robot_supports_left_side():
    assets = default_assets(Path(__file__).resolve().parents[2], side="left")
    prepared = prepare_robot(assets)
    try:
        assert prepared.side == "left"
        assert assets.arm_urdf.name == "a7__left.urdf"
        assert prepared.collision_link_names == tuple(A7_COLLISION_SPHERES["left"])
        yaml_text = prepared.sphere_path.read_text(encoding="utf-8")
        assert "Left_Shoulder_Pitch_Link:" in yaml_text
        assert "Left_Wrist_Roll_Link:" in yaml_text
        text = prepared.urdf_path.read_text(encoding="utf-8")
        assert "Left_Wrist_Roll_Link" in text
        assert "L7_to_O6_Envelope" in text
    finally:
        prepared.close()


def test_fixed_station_world_toggles_pipe():
    world = fixed_station_world(include_pipe=True)
    assert "fixed_table" in world["cuboid"]
    assert "dn110_pipe" in world["cylinder"]
    without_pipe = fixed_station_world(include_pipe=False)
    assert "fixed_table" in without_pipe["cuboid"]
    assert "cylinder" not in without_pipe


def test_box_sdf_sign_matches_clearance():
    center = np.asarray([0.0, 0.0, 0.0])
    half = np.asarray([1.0, 1.0, 1.0])
    points = np.asarray([[2.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    values = _box_sdf(points, center, half)
    assert values[0] == 1.0
    assert values[1] == -1.0
    assert values[2] == -0.5


def test_obb_vs_box_clearance_is_positive_when_separated():
    rotation = np.eye(3)
    table_center = np.asarray([0.0, 0.0, 0.0])
    table_half = np.asarray([1.0, 1.0, 0.1])
    pipe_half = np.asarray([0.05, 0.05, 0.05])
    clearance = _obb_vs_box_clearance(
        rotation, np.asarray([0.0, 0.0, 0.3]), pipe_half, table_center, table_half
    )
    assert abs(clearance - 0.15) < 1e-9
    penetrating = _obb_vs_box_clearance(
        rotation, np.asarray([0.0, 0.0, 0.1]), pipe_half, table_center, table_half
    )
    assert penetrating < 0.0


def test_pose_matrix_matches_zyx_euler():
    rotation, translation = _pose_matrix((0.1, 0.2, 0.3, 0.0, 0.0, np.pi / 2))
    assert np.allclose(translation, [0.1, 0.2, 0.3])
    assert np.allclose(rotation @ np.asarray([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-9)


def _clearance_kwargs():
    return {
        "table_center": np.asarray(FIXED_STATION_TABLE_POSE_XYZ_M, dtype=float),
        "table_half": np.asarray(FIXED_STATION_TABLE_DIMS_M, dtype=float) / 2.0,
        "pipe_center": np.asarray(FIXED_STATION_PIPE_POSE_XYZ_M, dtype=float),
        "pipe_half": np.asarray(
            (FIXED_STATION_PIPE_RADIUS_M, FIXED_STATION_PIPE_RADIUS_M, FIXED_STATION_PIPE_HEIGHT_M / 2.0),
            dtype=float,
        ),
    }


def test_clearance_switches_dn110_phase_models():
    kwargs = _clearance_kwargs()
    pipe_center = np.asarray(FIXED_STATION_PIPE_POSE_XYZ_M, dtype=float)
    positions = np.asarray([[0.0, 0.0, 1.2], pipe_center], dtype=float)
    radii = np.asarray([0.05, 0.03], dtype=float)
    links = ("Right_Elbow_Pitch_Link", "O6_Envelope_Link")
    self_pairs = (np.zeros(0, dtype=int), np.zeros(0, dtype=int))
    contact = (0.49, -0.189, 0.95, 0.0, 0.0, 0.0)
    lift = (0.49, -0.189, 1.0, 0.0, 0.0, 0.0)

    clearance, pair = evaluate_clearance(
        positions, radii, links, self_pairs, "pregrasp", grasp_tcp_pose=contact, tcp_pose=lift, **kwargs
    )
    assert clearance < 0.0
    assert pair == "O6_Envelope_Link-dn110_pipe"

    clearance, pair = evaluate_clearance(
        positions, radii, links, self_pairs, "contact", grasp_tcp_pose=contact, tcp_pose=lift, **kwargs
    )
    assert clearance > 0.0
    assert pair != "O6_Envelope_Link-dn110_pipe"

    clearance, pair = evaluate_clearance(
        positions, radii, links, self_pairs, "descend", grasp_tcp_pose=contact, tcp_pose=lift, **kwargs
    )
    assert clearance > 0.0
    assert pair != "O6_Envelope_Link-dn110_pipe"

    clearance, pair = evaluate_clearance(
        positions, radii, links, self_pairs, "lift", grasp_tcp_pose=contact, tcp_pose=lift, **kwargs
    )
    assert clearance > 0.0
    assert pair != "O6_Envelope_Link-dn110_pipe"


def test_clearance_lift_attaches_pipe_and_forbids_table_contact():
    kwargs = _clearance_kwargs()
    positions = np.asarray([[0.0, 0.0, 1.2]], dtype=float)
    radii = np.asarray([0.05], dtype=float)
    links = ("Right_Elbow_Pitch_Link",)
    self_pairs = (np.zeros(0, dtype=int), np.zeros(0, dtype=int))
    contact = (0.49, -0.189, 0.95, 0.0, 0.0, 0.0)

    clearance, pair = evaluate_clearance(
        positions, radii, links, self_pairs, "lift", grasp_tcp_pose=contact,
        tcp_pose=(0.49, -0.189, 0.9, 0.0, 0.0, 0.0), **kwargs
    )
    assert clearance < 0.0
    assert pair == "dn110_pipe-fixed_table"

    clearance, pair = evaluate_clearance(
        positions, radii, links, self_pairs, "lift", grasp_tcp_pose=None,
        tcp_pose=(0.49, -0.189, 1.0, 0.0, 0.0, 0.0), **kwargs
    )
    assert clearance is None
    assert pair == "attached_pipe_requires_contact_pose"


def test_clearance_reports_self_collision_pair():
    kwargs = _clearance_kwargs()
    positions = np.asarray([[0.0, 0.0, 1.2], [0.0, 0.0, 1.25]], dtype=float)
    radii = np.asarray([0.05, 0.05], dtype=float)
    links = ("Right_Elbow_Pitch_Link", "Right_Wrist_Yaw_Link")
    self_pairs = (np.asarray([0]), np.asarray([1]))
    clearance, pair = evaluate_clearance(positions, radii, links, self_pairs, "pregrasp", **kwargs)
    assert clearance < 0.0
    assert pair == "Right_Elbow_Pitch_Link-Right_Wrist_Yaw_Link"


def test_historical_loader_skips_records_without_offline_pose(tmp_path):
    path = tmp_path / "history.json"
    path.write_text(json.dumps({"results": [{"verified": True}]}), encoding="utf-8")
    scenarios, skipped = load_historical(path)
    assert scenarios == []
    assert skipped and skipped[0]["index"] == 0


def test_historical_loader_imports_json_and_csv_records(tmp_path):
    json_path = tmp_path / "history.json"
    json_path.write_text(json.dumps({
        "results": [
            {"start_joints": [0.0] * 7, "target_pose_zyx": [0.3, 0.1, 0.2, 0.0, 0.0, 0.0]},
            {
                "scenario_id": "fixed", "side": "right", "start_joints": [0.0] * 7,
                "segments": [{"name": "pregrasp", "target_pose_zyx": [0.3, 0.1, 0.3, 0.0, 0.0, 0.0]}],
            },
            {"status": "failed"},
        ],
    }), encoding="utf-8")
    scenarios, skipped = load_historical(json_path)
    assert len(scenarios) == 2
    assert scenarios[0].start_joints == (0.0,) * 7
    assert scenarios[0].segments[0].target_pose_zyx == (0.3, 0.1, 0.2, 0.0, 0.0, 0.0)
    assert len(skipped) == 1 and skipped[0]["index"] == 2

    csv_path = tmp_path / "history.csv"
    csv_path.write_text(
        "scenario_id,side,start_joints,target_pose_zyx,tcp_offset_m\n"
        'row1,right,"[0,0,0,0,0,0,0]","[0.3,0.1,0.2,0,0,0]","[0,0,0]"\n'
        'row2,right,"0 0 0 0 0 0 0","0.3 0.1 0.2 0 0 0","0 0 0"\n'
        'bad,right,"[0,0,0]","[0.3,0.1,0.2,0,0,0]","0 0 0"\n',
        encoding="utf-8",
    )
    scenarios, skipped = load_historical(csv_path)
    assert [scenario.scenario_id for scenario in scenarios] == ["row1", "row2"]
    assert scenarios[1].start_joints == (0.0,) * 7
    assert scenarios[1].segments[0].target_pose_zyx == (0.3, 0.1, 0.2, 0.0, 0.0, 0.0)
    assert len(skipped) == 1 and skipped[0]["index"] == 2


def test_random_perturbation_is_reproducible():
    segment = Segment("pregrasp", (0.3, 0.1, 0.3, 0.0, 0.0, 0.0))
    base = [Scenario("fixed", "fixed", "right", (0.0, 0.0, 0.0), (0.0,) * 7, (segment,))]
    first = add_random_scenarios(base, 2, 0, 0.01, 0.05)
    second = add_random_scenarios(base, 2, 0, 0.01, 0.05)
    other = add_random_scenarios(base, 2, 1, 0.01, 0.05)
    assert len(first) == 3
    assert [scenario.scenario_id for scenario in first[1:]] == ["fixed:random:0000", "fixed:random:0001"]
    assert [scenario.segments for scenario in first] == [scenario.segments for scenario in second]
    assert [scenario.segments for scenario in first] != [scenario.segments for scenario in other]


def test_csv_and_json_report_fields_match(tmp_path):
    row = {
        "status": "ok", "ik_success": True, "collision_free_complete_path": True,
        "position_error_m": 0.0001, "rotation_error_rad": 0.001,
        "min_non_contact_clearance_m": 0.01, "joint_path_length_rad": 0.5,
        "tcp_path_length_m": 0.1, "max_joint_step_rad": 0.05, "p95_joint_step_rad": 0.04,
        "planning_time_s": 0.2, "warmup_time_s": 2.0, "trajectory_duration_s": 0.9,
        "max_velocity_rad_s": 1.5, "max_acceleration_rad_s2": 10.0,
        "gpu_memory_peak_allocated_bytes": 300000000, "gpu_memory_peak_reserved_bytes": 350000000,
        "collision_sample_count": 100, "failure_reason": None,
    }
    report = {"scenarios": [{"scenario_id": "s1", "source": "fixed", "sdk": row, "curobo": row}]}
    path = tmp_path / "report.csv"
    write_csv(path, report)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert set(rows[0]) == set(row) | {"scenario_id", "source", "backend"}
    assert rows[0]["position_error_m"] == "0.0001"
    assert rows[0]["rotation_error_rad"] == "0.001"
    assert rows[0]["gpu_memory_peak_allocated_bytes"] == "300000000"
    assert rows[0]["gpu_memory_peak_reserved_bytes"] == "350000000"


def test_viser_import_reports_missing_optional_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "viser", None)
    with pytest.raises(SystemExit) as excinfo:
        curobo_viz.import_viser()
    assert "optional" in str(excinfo.value)


def test_viser_frames_and_stage_colors_come_from_report():
    scenario = {
        "scenario_id": "s1",
        "segments": [
            {"name": "pregrasp", "target_pose_zyx": [0.3, 0.1, 0.3, 0.0, 0.0, 0.0]},
            {"name": "contact", "target_pose_zyx": [0.3, 0.1, 0.2, 0.0, 0.0, 0.0]},
            {"name": "lift", "target_pose_zyx": [0.3, 0.1, 0.3, 0.0, 0.0, 0.0]},
        ],
        "curobo": {
            "trajectory": {
                "q": [[0.0] * 7, [0.05] + [0.0] * 6, [0.05, 0.05] + [0.0] * 5],
                "time_s": [0.0, 0.1, 0.2],
                "stages": ["pregrasp", "contact", "lift"],
                "tcp_xyz": [[0.0, 0.0, 0.5], [0.05, 0.0, 0.5], [0.05, 0.05, 0.5]],
                "tcp_poses": [[0.0, 0.0, 0.5, 0.0, 0.0, 0.0]] * 3,
            },
            "frame_clearance_m": [0.02, -0.01, 0.03],
            "collision_samples": [{
                "sample": 5, "raw_sample": 1, "stage": "contact",
                "pair": "O6_Envelope_Link-dn110_pipe", "clearance_m": -0.01,
                "available": True, "tcp_xyz": [0.05, 0.0, 0.5],
            }],
        },
    }
    frames = curobo_viz.frame_table(scenario, "curobo")
    assert len(frames) == 3
    assert frames[0]["colliding"] is False
    assert frames[1]["colliding"] is True
    assert frames[1]["pairs"] == ["O6_Envelope_Link-dn110_pipe"]
    assert frames[1]["clearance_m"] == -0.01
    text = curobo_viz.frame_text(frames[1])
    assert "stage=contact" in text
    assert "O6_Envelope_Link-dn110_pipe" in text
    colors = curobo_viz.segment_colors(["pregrasp", "contact", "lift"], "sdk")
    assert np.allclose(colors[0], curobo_viz.STAGE_COLORS["contact"])
    assert np.allclose(colors[1], curobo_viz.STAGE_COLORS["lift"])
    dimmed = curobo_viz.segment_colors(["pregrasp", "contact", "lift"], "curobo")
    assert np.allclose(
        dimmed[0], np.asarray(curobo_viz.STAGE_COLORS["contact"]) * curobo_viz.BACKEND_BRIGHTNESS["curobo"]
    )
    points = curobo_viz.line_points([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    assert points.shape == (1, 2, 3)
    assert tuple(curobo_viz.contact_tcp_pose(scenario)) == (0.3, 0.1, 0.2, 0.0, 0.0, 0.0)


def test_viser_attached_pipe_and_arm_poses_follow_phase():
    contact = (0.49, -0.189, 0.95, 0.0, 0.0, 0.0)
    lift = (0.49, -0.189, 1.0, 0.0, 0.0, 0.0)
    pose = curobo_viz.attached_pipe_pose(lift, contact)
    expected = np.asarray(FIXED_STATION_PIPE_POSE_XYZ_M, dtype=float) + np.asarray([0.0, 0.0, 0.05])
    assert np.allclose(pose[:3], expected)
    assert np.allclose(pose[3:], [1.0, 0.0, 0.0, 0.0], atol=1e-6)

    assets = default_assets(Path(__file__).resolve().parents[2])
    poses = curobo_viz.arm_link_poses(assets.arm_urdf, [0.0] * 7)
    assert np.allclose(poses["O6_Envelope_Link"][0], [0.0, -0.171, 0.6425], atol=1e-4)
    assert np.allclose(poses["A7_TCP"][0], [0.0225, -0.171, 0.713], atol=1e-4)


def test_viser_mesh_builders():
    vertices, faces = curobo_viz.box_mesh((0.0, 0.0, 0.0), (2.0, 4.0, 6.0))
    assert vertices.shape == (8, 3) and faces.shape == (12, 3)
    assert np.allclose(vertices.min(axis=0), (-1.0, -2.0, -3.0))
    vertices, faces = curobo_viz.cylinder_mesh((0.0, 0.0, 0.0), 0.05, 0.2, segments=8)
    assert vertices.shape == (18, 3) and faces.shape == (32, 3)
    assert np.allclose(vertices[:, 2].min(), -0.1)
    assert np.allclose(vertices[:, 2].max(), 0.1)
