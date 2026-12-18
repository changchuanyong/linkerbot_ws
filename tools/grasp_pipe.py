#!/usr/bin/env python3
"""RGB-D DN110 grasp assistant for A7 + O6.

Dry-run by default. Hardware motion requires --execute and operator confirmation.
O6 closure uses an explicit real-hand angle target; MuJoCo hand targets are not used.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import foundationpose_grasp
import grasp_camera

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import plan_pipe_grasp as planner
import goto_pose as goto
import replay_drag_state as replay

# Measured on the installed head Gemini at 640x480.  The camera entrypoint
# currently defaults to 848x480, so scale this ROI for other configured sizes.
DEFAULT_BELT_ROI_PX = (25, 265, 615, 445)
DEFAULT_BELT_IMAGE_SIZE = (640, 480)


def default_belt_roi(image_size):
    """Scale the reference belt ROI to the configured RGB image size."""
    width, height = (int(image_size[0]), int(image_size[1]))
    ref_width, ref_height = DEFAULT_BELT_IMAGE_SIZE
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid camera image size: {width}x{height}")
    sx, sy = width / ref_width, height / ref_height
    left, top, right, bottom = DEFAULT_BELT_ROI_PX
    roi = (
        max(0, min(width - 1, round(left * sx))),
        max(0, min(height - 1, round(top * sy))),
        max(1, min(width, round(right * sx))),
        max(1, min(height, round(bottom * sy))),
    )
    if not (roi[0] < roi[2] and roi[1] < roi[3]):
        raise ValueError(f"scaled belt ROI is invalid for {width}x{height}: {roi}")
    return roi


def connect_o6(side, channel):
    try:
        from linkerbot_hand import HandDevice
        from linkerbot_transport.can import CANTransport
    except ImportError:
        sdk_root = Path.home() / "robot_stack" / "sources"
        for relative in ("linkerbot-hand-python-sdk/src", "linkerbot-transport/src"):
            candidate = sdk_root / relative
            if candidate.is_dir():
                sys.path.insert(0, str(candidate))
        try:
            from linkerbot_hand import HandDevice
            from linkerbot_transport.can import CANTransport
        except ImportError as exc:
            raise RuntimeError("找不到 linkerbot_hand/linkerbot_transport；无法控制 O6") from exc

    hand = HandDevice(model="O6", side=side, transport=CANTransport(channel))
    hand.open()
    info = hand.get_device_info(timeout=1.0)
    if info.model != "O6" or info.side.value != side:
        hand.close()
        raise RuntimeError(f"手部身份不匹配，期望 O6/{side}，实际 {info}")
    print(f"[hand] connected O6 {side}, serial={info.serial_number}, channel={channel}", flush=True)
    return hand


def close_o6(hand, target_percent, speed, timeout):
    """Send a close target; return whether target reached or motion settled short."""
    before = list(hand.get_angles(timeout=1.0).percent)
    print(f"[hand] close from {np.round(before, 1).tolist()} to {target_percent}%; speed raw={speed}", flush=True)
    speed_ack = hand.set_speeds([speed] * 6).wait(timeout=1.0)
    print(f"[hand] speed acknowledged: {speed_ack}", flush=True)
    angle_ack = hand.set_percent_angles(target_percent).wait(timeout=1.0)
    print(f"[hand] close target acknowledged: {angle_ack}; waiting for angle feedback", flush=True)

    deadline = time.monotonic() + timeout
    last_report = 0.0
    last_angles = None
    last_change = time.monotonic()
    while time.monotonic() < deadline:
        time.sleep(0.5)
        sample = hand.get_angles(timeout=1.0)
        current = list(sample.percent)
        if all(abs(float(actual) - target) <= 3.0
               for actual, target in zip(current, target_percent)):
            print(f"[hand] target reached: {np.round(current, 1).tolist()}%", flush=True)
            return True
        now = time.monotonic()
        rounded = tuple(round(float(value), 1) for value in current)
        if rounded != last_angles:
            last_angles = rounded
            last_change = now
        if now - last_report >= 2.0:
            try:
                currents = list(hand.get_currents(timeout=1.0).raw)
            except Exception:
                currents = None
            print(f"[hand] closing feedback={np.round(current, 1).tolist()}% current_raw={currents}", flush=True)
            last_report = now
        # Do not classify a brief low-speed plateau as a stall. If feedback has
        # remained unchanged for several seconds, stop waiting and let the human
        # inspect; this is not treated as successful grasp detection.
        if now - last_change >= 4.0 and now - (deadline - timeout) >= 5.0:
            print("[hand] feedback settled short of target; possible object contact, obstruction, or command issue.", flush=True)
            return False
    raise RuntimeError(
        "O6 闭合反馈超时。停在 grasp 位，不自动抬升；检查手部状态和目标命令"
    )


def ask(prompt: str) -> None:
    try:
        input(prompt + " [Enter 继续 / Ctrl-C 中止] ")
    except EOFError as exc:
        raise RuntimeError("需要交互式终端确认；未收到确认，停止") from exc


def wait_until_settled(arm, timeout: float) -> None:
    """Block until joint feedback is stationary; keep waiting instead of aborting."""
    attempts = 0
    while not goto._settle(arm, timeout):
        attempts += 1
        print(f"[settle] 反馈仍在变化，继续阻塞等待（累计 {attempts * timeout:.0f} s）", flush=True)


def get_pose_ik(arm, Pose, T, seed, limits):
    target = Pose.from_list(planner.pose_matrix_to_zyx(T))
    result = goto._solve_ik(arm, target, seed, seed, limits)
    return target, result


def estimate_joint_motion_seconds(q_from, q_to, velocity, *, floor=0.0):
    """Estimate simultaneous joint motion time for the dry-run intersection check."""
    velocity = float(velocity)
    if velocity <= 0.0 or not math.isfinite(velocity):
        return float("inf")
    delta = np.asarray(q_to, dtype=float) - np.asarray(q_from, dtype=float)
    if delta.shape != (7,) or not np.isfinite(delta).all():
        return float("inf")
    return max(float(floor), float(np.max(np.abs(delta))) / velocity)


def estimate_cartesian_motion_seconds(T_from, T_to, linear_velocity,
                                      angular_velocity, *, floor=0.0):
    """Estimate a MoveL duration from translation and rotation distance.

    The SDK performs the actual interpolation, so this is deliberately a
    conservative scheduling estimate used only to decide when to leave the
    pregrasp wait pose.  Translation and rotation are simultaneous; the
    slower component determines the duration.
    """
    linear_velocity = float(linear_velocity)
    angular_velocity = float(angular_velocity)
    if (linear_velocity <= 0.0 or angular_velocity <= 0.0
            or not math.isfinite(linear_velocity)
            or not math.isfinite(angular_velocity)):
        return float("inf")
    first = np.asarray(T_from, dtype=float)
    second = np.asarray(T_to, dtype=float)
    if (first.shape != (4, 4) or second.shape != (4, 4)
            or not np.isfinite(first).all() or not np.isfinite(second).all()):
        return float("inf")
    translation_m = float(np.linalg.norm(second[:3, 3] - first[:3, 3]))
    relative = first[:3, :3].T @ second[:3, :3]
    cosine = float(np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0))
    rotation_rad = float(math.acos(cosine))
    return max(float(floor), translation_m / linear_velocity,
               rotation_rad / angular_velocity)


def interception_wait_seconds(contact_deadline, approach_seconds, now=None,
                               safety_margin=0.10):
    """Return how long to hold at pregrasp before starting the approach."""
    if contact_deadline is None:
        return 0.0
    now = time.monotonic() if now is None else float(now)
    approach_seconds = float(approach_seconds)
    safety_margin = max(0.0, float(safety_margin))
    if not math.isfinite(approach_seconds):
        return 0.0
    return max(0.0, float(contact_deadline) - now
               - approach_seconds - safety_margin)


def nearest_cached_seed(target_matrix, cache, fallback):
    """Return a nearby pregrasp seed without querying the robot again.

    The grasp library is object-centric, so neighboring candidates usually
    have nearby palm positions. Reusing the closest solved pregrasp avoids
    restarting every IK solve from the same recorded arm posture.
    """
    if not cache:
        return list(fallback)
    target_position = np.asarray(target_matrix, dtype=float)[:3, 3]
    _, seed = min(cache, key=lambda item: float(
        np.linalg.norm(item[0] - target_position)))
    return list(seed)


def choose_foundationpose_orientation(arm, Pose, T_base_object, library, object_data,
                                      side, tcp_offset, current, limits, mode, probe_limit):
    """Choose a FoundationPose orientation using a read-only A7 IK probe."""
    hypotheses = foundationpose_grasp.orientation_hypotheses(T_base_object, mode)
    if mode != "auto":
        return hypotheses[0][1], hypotheses[0][0], {hypotheses[0][0]: None}
    if not isinstance(probe_limit, int) or probe_limit <= 0:
        raise ValueError("--orientation-probe-limit must be a positive integer")
    ordered = sorted(library["candidates"], key=lambda c: (
        c["candidate_id"] not in set(library.get("recommended_candidate_ids", [])),
        not c.get("yaw_validation", {}).get("all_passed", False),
        -int(c.get("yaw_validation", {}).get("passed", 0))))
    probe_candidates = ordered[:probe_limit]
    scores = {}
    examples = {}
    for name, hypothesis_pose in hypotheses:
        passed = 0
        passed_ids = []
        for candidate, T_palm, outward in planner.library_poses(
                hypothesis_pose, {**library, "candidates": probe_candidates}, object_data):
            T_pre = T_palm.copy()
            T_pre[:3, 3] += 0.08 * outward
            target = Pose.from_list(planner.pose_matrix_to_zyx(
                planner.palm_to_sdk_tcp_pose(T_pre, side, tcp_offset)))
            try:
                arm.inverse_kinematics(target, current_angles=current)
            except Exception:  # noqa: BLE001 - one failed probe is expected
                continue
            passed += 1
            if len(passed_ids) < 5:
                passed_ids.append(candidate["candidate_id"])
        scores[name] = passed
        examples[name] = passed_ids
    print("[orientation] IK probe:", json.dumps({
        name: {"pregrasp_ok": scores[name], "examples": examples[name]}
        for name, _ in hypotheses
    }, ensure_ascii=False), flush=True)
    best_name = max((name for name, _ in hypotheses), key=lambda name: scores[name])
    if scores[best_name] == 0:
        position = np.asarray(T_base_object[:3, 3], dtype=float)
        raise RuntimeError(
            "FoundationPose raw/Ry180 orientation hypotheses both have zero "
            f"pregrasp IK solutions in the first {len(probe_candidates)} candidates; "
            "the target is not reachable with the current camera calibration, arm side, "
            f"or TCP. T_base_object origin={position.round(4).tolist()}"
        )
    print(f"[orientation] selected FoundationPose hypothesis={best_name}", flush=True)
    return dict(hypotheses)[best_name], best_name, scores


def recover_abort_home(arm, args, *, enabled, holding_object):
    """Best-effort controlled return to the configured zero pose after abort.

    This is intentionally skipped when a pipe may be held: moving an unknown
    load to zero can drop it or collide with the environment.  The caller must
    keep the arm enabled until this routine finishes or reports failure.
    """
    if not enabled:
        print("[abort-home] A7 was not enabled; no recovery motion sent.", flush=True)
        return False
    if holding_object:
        print("[abort-home] 可能仍夹持管件；为避免掉落，不自动回零。请现场急停/接管。", flush=True)
        return False
    try:
        arm.emergency_stop()
        current = list(arm.get_angles())
        target = list(args.abort_home_joints)
        path = split_joint_path(current, target, args.abort_home_step)
        print("[abort-home] Ctrl-C/SIGHUP detected; returning to zero pose "
              f"from {np.round(current, 4).tolist()} in {len(path)} segments.", flush=True)
        arm.set_velocities([args.abort_home_velocity] * goto.NUM_JOINTS)
        arm.set_accelerations([args.abort_home_acceleration] * goto.NUM_JOINTS)
        for index, waypoint in enumerate(path, start=1):
            arm.move_j(waypoint)
            wait_until_settled(arm, args.abort_home_settle_timeout)
            measured = list(arm.get_angles())
            error = max(abs(float(a) - float(b)) for a, b in zip(measured, waypoint))
            print(f"[abort-home] segment {index}/{len(path)} max error={error:.4f} rad", flush=True)
            if error > args.joint_tolerance:
                raise RuntimeError(f"abort-home joint error {error:.4f} rad exceeds tolerance")
        final = list(arm.get_angles())
        error = max(abs(float(a) - float(b)) for a, b in zip(final, target))
        if error > args.joint_tolerance:
            raise RuntimeError(f"abort-home final error {error:.4f} rad exceeds tolerance")
        print("[abort-home] reached configured zero pose; motors remain enabled for inspection.", flush=True)
        return True
    except Exception as exc:  # noqa: BLE001 - safety fallback must not mask original abort
        print(f"[abort-home] recovery failed: {exc}; leaving arm stopped for现场接管。", flush=True)
        try:
            arm.emergency_stop()
        except Exception:
            pass
        return False


def split_joint_path(q_start, q_goal, max_step):
    """Linear joint-space waypoints; each adjacent step is <= max_step rad."""
    a = np.asarray(q_start, dtype=float)
    b = np.asarray(q_goal, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("joint waypoint vectors must have the same 1-D shape")
    if not math.isfinite(max_step) or max_step <= 0:
        raise ValueError("max_step must be finite and positive")
    n = max(1, int(math.ceil(float(np.max(np.abs(b - a))) / max_step)))
    return [((1.0 - i / n) * a + (i / n) * b).tolist() for i in range(1, n + 1)]


def load_recorded_trajectory(path):
    """Load the full joint trajectory used by replay_drag_state.py."""
    source = Path(path) if path is not None else replay.latest_record()
    _, recorded = replay.load_path(source)
    return source, recorded


def build_recorded_path_waypoints(current, recorded, max_step, simplify_tolerance,
                                  max_start_delta):
    """Mirror replay_drag_state's nearest-sample -> final forward replay path."""
    current = np.asarray(current, dtype=float)
    recorded = np.asarray(recorded, dtype=float)
    if recorded.ndim != 2 or recorded.shape[1] != goto.NUM_JOINTS or len(recorded) < 2:
        raise ValueError("CSV trajectory must contain at least two 7-joint samples")
    distances = np.max(np.abs(recorded - current[None, :]), axis=1)
    nearest_index = int(np.argmin(distances))
    nearest_error = float(distances[nearest_index])
    if nearest_error > max_start_delta:
        raise RuntimeError(
            f"当前姿态离 CSV 轨迹最近点 {nearest_index} 仍有 {nearest_error:.3f} rad，"
            f"超过 --max-start-delta {max_start_delta:.3f} rad；不会自动接入"
        )
    remaining = recorded[nearest_index:]
    if len(remaining) < 2:
        raise RuntimeError("当前状态最近的是 CSV 最终点，后面没有正向轨迹可回放；请确认方向/起始姿态")
    reduced = replay.simplify_path(remaining, simplify_tolerance)
    # As in replay_drag_state, bridge current state to the nearest recorded
    # sample, then replay the recorded suffix all the way to its final sample.
    path = np.vstack((current, reduced))
    waypoints = replay.bound_steps(path, max_step)[1:]
    bridge_delta = float(np.max(np.abs(recorded[nearest_index] - current)))
    return nearest_index, nearest_error, bridge_delta, waypoints


def palm_object_center_metrics(T_base_object, T_base_palm, object_data):
    """Return CAD-bounds center, palm origin, and their base-frame separation."""
    bounds = np.asarray(object_data["bounds_object_m"], dtype=float)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all():
        raise ValueError("object bounds_object_m must be a finite 2x3 array")
    center_object = bounds.mean(axis=0)
    center_base = T_base_object[:3, :3] @ center_object + T_base_object[:3, 3]
    palm_base = np.asarray(T_base_palm, dtype=float)[:3, 3]
    palm_minus_center = palm_base - center_base
    distance_m = float(np.linalg.norm(palm_minus_center))
    return {
        "object_center_base_m": center_base.tolist(),
        "palm_origin_base_m": palm_base.tolist(),
        "palm_minus_center_base_m": palm_minus_center.tolist(),
        "distance_m": distance_m,
        "distance_mm": distance_m * 1000.0,
    }


def capture_rgbd_observation(args, planner, T_base_camera, capture_args, *, verbose=False):
    """Capture one RGB-D frame and segmentation result for reuse by later stages."""
    configured_size = (args.width, args.height)
    belt_roi = args.belt_roi or default_belt_roi(configured_size)
    expected_size = configured_size if args.belt_roi is None else None
    return planner.get_rgbd_observation(
        capture_args, T_base_camera,
        belt_roi_px=belt_roi,
        expected_image_size=expected_size,
        show_preview=False,
        verbose=verbose,
    )


def fit_object_pose_from_capture(args, fit_elbow, T_base_camera, captured):
    """Fit CAD pose from an already captured RGB-D frame."""
    points, evidence, rgb, depth, K = captured
    t_obj, R_obj, fit = fit_elbow(
        points, None, max_surface_rms=args.max_fit_rms_mm / 1000.)
    if fit["surface_rms_m"] > args.max_fit_rms_mm / 1000.:
        raise RuntimeError("CAD 拟合误差超过阈值，停止抓取")
    T_base_object = np.eye(4)
    T_base_object[:3, :3], T_base_object[:3, 3] = R_obj, t_obj
    # auto_pipe_points() already returns points in the A7 base frame.  Do not
    # apply T_base_camera a second time; that would corrupt conveyor velocity,
    # especially its vertical component.
    points_base = np.asarray(points, dtype=float)
    component_center = np.median(points_base, axis=0)
    if not np.isfinite(component_center).all():
        raise RuntimeError("RGB-D 管道点云中心无效，无法建立动态场景参考")
    evidence = dict(evidence)
    evidence["component_center_base_m"] = component_center.tolist()
    evidence["motion_measurement_method"] = "rgbd_component_median"
    print("[fit]", json.dumps({
        "rms_mm": fit["surface_rms_m"] * 1000,
        "depth_points": fit.get("pixels"),
        "bbox": evidence.get("component_bbox_xywh"),
    }, ensure_ascii=False), flush=True)
    return T_base_object, evidence, rgb, depth, K, fit


def _yaw_rotation(yaw):
    """Return a base-frame rotation about the calibrated vertical axis."""
    c, s = math.cos(float(yaw)), math.sin(float(yaw))
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def _x_rotation(angle):
    """Return a fixed U009 resting roll about the object-local X axis."""
    c, s = math.cos(float(angle)), math.sin(float(angle))
    return np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])


def alternate_fast_yaw_pose(T_base_object, object_data):
    """Return the other PCA 180-degree yaw hypothesis, preserving object center.

    RGB-D PCA determines an unoriented major axis. The configured fast pose
    chooses one representative, but the opposite representative can place the
    whole palm family on the other side of the arm workspace. Keep the CAD
    bounds center fixed while rotating only the object-frame orientation.
    """
    T = np.asarray(T_base_object, dtype=float)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError("T_base_object must be a finite 4x4 transform")
    bounds = np.asarray(object_data.get("bounds_object_m"), dtype=float)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all():
        raise ValueError("object bounds_object_m must be a finite 2x3 array")
    center_object = bounds.mean(axis=0)
    center_base = T[:3, :3] @ center_object + T[:3, 3]
    alternate = T.copy()
    alternate[:3, :3] = _yaw_rotation(math.pi) @ T[:3, :3]
    alternate[:3, 3] = center_base - alternate[:3, :3] @ center_object
    return alternate


def estimate_fast_object_pose(points_base, evidence, object_data, T_base_camera,
                              *, model_vertices=None, resting_roll_deg=22.0,
                              yaw_offset_deg=0.0, support_clearance_m=0.001,
                              min_pca_ratio=1.15):
    """Estimate a constrained U009 pose without CAD registration.

    The real conveyor setup constrains the part to a known resting roll.  The
    fast estimator therefore solves only the horizontal yaw and translation:
    PCA of the segmented RGB-D component supplies yaw, the observed projected
    bounds supply x/y, and the fitted belt plane supplies z.  CAD vertices are
    used only for known model extents; no point-to-model registration is run.
    """
    points = np.asarray(points_base, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 80:
        raise RuntimeError("RGB-D 管道点云数量不足，无法进行快速姿态估计")
    if not np.isfinite(points).all():
        raise RuntimeError("RGB-D 管道点云包含无效坐标，无法进行快速姿态估计")

    xy = points[:, :2]
    xy_center = np.median(xy, axis=0)
    centered = xy - xy_center
    covariance = centered.T @ centered / max(1, len(centered) - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)
    major = eigenvectors[:, order[-1]]
    major_value = float(eigenvalues[order[-1]])
    minor_value = float(eigenvalues[order[-2]])
    pca_ratio = major_value / max(minor_value, 1e-12)
    if not math.isfinite(pca_ratio) or pca_ratio < float(min_pca_ratio):
        raise RuntimeError(
            f"RGB-D 管道轮廓方向不稳定：PCA ratio={pca_ratio:.3f} "
            f"< {float(min_pca_ratio):.3f}")
    # PCA has a 180-degree sign ambiguity.  The U009 library object X axis is
    # the opposite representative of the image component's major axis; the
    # production default therefore applies a 180-degree gauge correction.
    # Keep the option explicit for a different object-frame calibration.
    if major[0] < 0.0 or (abs(major[0]) < 1e-12 and major[1] < 0.0):
        major = -major
    yaw = math.atan2(float(major[1]), float(major[0])) + math.radians(float(yaw_offset_deg))
    rotation = _yaw_rotation(yaw) @ _x_rotation(math.radians(float(resting_roll_deg)))

    if model_vertices is None:
        bounds = np.asarray(object_data.get("bounds_object_m"), dtype=float)
        if bounds.shape != (2, 3) or not np.isfinite(bounds).all():
            raise ValueError("object bounds_object_m must be a finite 2x3 array")
        corners = np.array([
            [x, y, z]
            for x in bounds[:, 0]
            for y in bounds[:, 1]
            for z in bounds[:, 2]
        ], dtype=float)
        model_vertices = corners
    else:
        model_vertices = np.asarray(model_vertices, dtype=float)
    if model_vertices.ndim != 2 or model_vertices.shape[1] != 3 or len(model_vertices) < 4:
        raise ValueError("model_vertices must be an Nx3 array")
    if not np.isfinite(model_vertices).all():
        raise ValueError("model_vertices contains non-finite coordinates")

    # Use the segmented component center for x/y.  Aligning the observed bbox
    # to the full model bounds is tempting, but it biases the object origin
    # whenever the RGB-D frame sees only part of the elbow.  The object.json
    # bounds center supplies the fixed object-frame offset.
    bounds = np.asarray(object_data.get("bounds_object_m"), dtype=float)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all():
        raise ValueError("object bounds_object_m must be a finite 2x3 array")
    center_object = bounds.mean(axis=0)
    world_model = model_vertices @ rotation.T
    component_center = np.median(points, axis=0)
    translation = np.zeros(3, dtype=float)
    translation[:2] = component_center[:2] - (rotation @ center_object)[:2]

    plane_point_camera = evidence.get("plane_point_camera_m")
    plane_point_base = evidence.get("plane_point_base_m")
    if plane_point_base is not None:
        plane_point_base = np.asarray(plane_point_base, dtype=float)
    elif plane_point_camera is not None:
        plane_point_camera = np.asarray(plane_point_camera, dtype=float)
        if plane_point_camera.shape == (3,) and np.isfinite(plane_point_camera).all():
            plane_point_base = (np.asarray(T_base_camera, dtype=float)[:3, :3]
                                @ plane_point_camera
                                + np.asarray(T_base_camera, dtype=float)[:3, 3])
    if plane_point_base is None or plane_point_base.shape != (3,) or not np.isfinite(plane_point_base).all():
        # Older evidence did not expose a plane point.  This fallback remains
        # usable, but the returned pose is marked lower confidence below.
        translation[2] = float(np.median(points[:, 2])) - float(np.median(world_model[:, 2]))
        support_source = "component_median_fallback"
    else:
        translation[2] = (float(plane_point_base[2]) - float(world_model[:, 2].min())
                          + float(support_clearance_m))
        support_source = "fitted_belt_plane"

    T_base_object = np.eye(4)
    T_base_object[:3, :3] = rotation
    T_base_object[:3, 3] = translation
    evidence = dict(evidence)
    evidence.update({
        "perception": "rgbd-fast",
        "fast_pose_method": "component_xy_pca_fixed_resting_roll",
        "fast_pose_yaw_deg": float(math.degrees(yaw)),
        "fast_pose_yaw_offset_deg": float(yaw_offset_deg),
        "fast_pose_resting_roll_deg": float(resting_roll_deg),
        "fast_pose_pca_ratio": float(pca_ratio),
        "fast_pose_support_source": support_source,
        "component_center_base_m": component_center.tolist(),
        "fast_pose_object_center_base_m": (
            T_base_object[:3, :3] @ center_object + T_base_object[:3, 3]
        ).tolist(),
        "motion_measurement_method": "rgbd_component_median",
    })
    return T_base_object, evidence


def fit_fast_object_pose_from_capture(args, T_base_camera, object_data, captured,
                                       model_vertices=None):
    """Build a constrained U009 pose from one cached RGB-D capture."""
    points, evidence, rgb, depth, K = captured
    T_base_object, evidence = estimate_fast_object_pose(
        points, evidence, object_data, T_base_camera,
        model_vertices=model_vertices,
        resting_roll_deg=args.fast_resting_roll_deg,
        yaw_offset_deg=args.fast_yaw_offset_deg,
        support_clearance_m=args.fast_support_clearance_mm / 1000.0,
        min_pca_ratio=args.fast_min_pca_ratio,
    )
    print("[fast-pose] " + json.dumps({
        "yaw_deg": evidence["fast_pose_yaw_deg"],
        "yaw_offset_deg": evidence["fast_pose_yaw_offset_deg"],
        "pca_ratio": evidence["fast_pose_pca_ratio"],
        "support": evidence["fast_pose_support_source"],
        "object_center_base_m": evidence["fast_pose_object_center_base_m"],
        "component_center_base_m": evidence["component_center_base_m"],
        "bbox": evidence.get("component_bbox_xywh"),
    }, ensure_ascii=False), flush=True)
    return T_base_object, evidence, rgb, depth, K, None


def observe_object_pose(args, planner, fit_elbow, T_base_camera, object_data,
                        capture_args, model_vertices=None):
    """Capture one RGB-D object pose without changing any configured paths."""
    configured_size = (args.width, args.height)
    belt_roi = args.belt_roi or default_belt_roi(configured_size)
    expected_size = configured_size if args.belt_roi is None else None
    if args.perception == "foundationpose":
        T_base_object, evidence, rgb, depth, K = foundationpose_grasp.estimate(
            args, T_base_camera, object_data,
            belt_roi_px=belt_roi,
            expected_image_size=expected_size,
        )
        return T_base_object, evidence, rgb, depth, K, None
    captured = capture_rgbd_observation(
        args, planner, T_base_camera, capture_args, verbose=True)
    if args.perception == "rgbd-fast":
        return fit_fast_object_pose_from_capture(
            args, T_base_camera, object_data, captured, model_vertices)
    return fit_object_pose_from_capture(args, fit_elbow, T_base_camera, captured)


def object_bbox_is_interior(args, evidence):
    """Return whether enough of the detected component is away from ROI edges."""
    bbox = evidence.get("component_bbox_xywh") if isinstance(evidence, dict) else None
    if bbox is None or len(bbox) != 4:
        return False
    x, y, w, h = (float(value) for value in bbox)
    if not all(math.isfinite(value) for value in (x, y, w, h)) or w <= 0 or h <= 0:
        return False
    roi = args.belt_roi or default_belt_roi((args.width, args.height))
    left, top, right, bottom = (float(value) for value in roi)
    margin = float(getattr(args, "object_edge_margin", 12.0))
    return (x >= left + margin and y >= top + margin
            and x + w <= right - margin and y + h <= bottom - margin)


def observe_full_object_pose_when_ready(args, capture_observe, fit_observe):
    """Gate CAD fit and reuse the accepted RGB-D frame for that fit."""
    captured = capture_observe()
    if not object_bbox_is_interior(args, captured[1]):
        raise RuntimeError("管道仍靠近相机 ROI 边缘，暂不进行 CAD fit")
    fitted = fit_observe(captured)
    if not object_bbox_is_interior(args, fitted[1]):
        raise RuntimeError("CAD fit 采集帧中的管道仍不完整，等待下一帧")
    return fitted


def observe_component_center(args, planner, T_base_camera, capture_args):
    """Capture a fast RGB-D component center for conveyor-speed tracking."""
    captured = capture_rgbd_observation(
        args, planner, T_base_camera, capture_args, verbose=False)
    points, evidence, rgb, depth, K = captured
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 20:
        raise RuntimeError("RGB-D 管道点云数量不足，无法测量传送带速度")
    # get_rgbd_observation() returns auto_pipe_points() in the A7 base frame.
    # The camera transform has already been applied upstream.
    points_base = points
    center_base = np.median(points_base, axis=0)
    if not np.isfinite(center_base).all():
        raise RuntimeError("RGB-D 管道点云中心无效，无法测量传送带速度")
    T_base_component = np.eye(4)
    T_base_component[:3, 3] = center_base
    evidence = dict(evidence)
    evidence["component_center_base_m"] = center_base.tolist()
    evidence["speed_measurement_method"] = "rgbd_component_median"
    return T_base_component, evidence, rgb, depth, K, None


def predict_object_pose(T_base_object, velocity_world, horizon_s):
    """Predict translation while preserving the latest observed orientation."""
    predicted = np.asarray(T_base_object, dtype=float).copy()
    predicted[:3, 3] += np.asarray(velocity_world, dtype=float) * float(horizon_s)
    return predicted


def classify_conveyor_velocity(velocity, min_motion_speed_m_s=0.005,
                               max_cross_axis_speed_m_s=0.008,
                               conveyor_axis="y", conveyor_direction=1):
    """Validate motion against the configured belt direction.

    Small components perpendicular to the belt are expected from RGB-D
    segmentation and depth noise.  A large perpendicular component, however,
    means that the two observations are probably different components or the
    segmentation center is unstable; it must not be silently classified as a
    stopped belt.
    """
    velocity = np.asarray(velocity, dtype=float).reshape(-1)
    if velocity.shape != (3,) or not np.isfinite(velocity).all():
        raise RuntimeError("RGB-D 速度包含无效分量，拒绝用于动态拦截")
    min_motion_speed_m_s = float(min_motion_speed_m_s)
    max_cross_axis_speed_m_s = float(max_cross_axis_speed_m_s)
    if min_motion_speed_m_s < 0.0 or max_cross_axis_speed_m_s < 0.0:
        raise ValueError("motion direction thresholds must be nonnegative")
    conveyor_axis = str(conveyor_axis).lower()
    if conveyor_axis not in ("x", "y"):
        raise ValueError("conveyor_axis must be 'x' or 'y'")
    conveyor_direction = int(conveyor_direction)
    if conveyor_direction not in (-1, 1):
        raise ValueError("conveyor_direction must be -1 or 1")
    vx, vy, vz = map(float, velocity)
    axis_index = {"x": 0, "y": 1}[conveyor_axis]
    axis_velocity = float(velocity[axis_index])
    expected_axis_velocity = conveyor_direction * axis_velocity
    horizontal_speed = math.hypot(vx, vy)
    cross_indices = [index for index in (0, 1, 2) if index != axis_index]
    cross_axis_speed = float(np.linalg.norm(velocity[cross_indices]))
    if horizontal_speed < min_motion_speed_m_s:
        return {
            "state": "static",
            "axis": conveyor_axis,
            "direction": conveyor_direction,
            "axis_speed_m_s": abs(axis_velocity),
            "horizontal_speed_m_s": horizontal_speed,
            "cross_axis_speed_m_s": cross_axis_speed,
        }
    if expected_axis_velocity <= 0.0:
        raise RuntimeError(
            "RGB-D 速度方向与传送带不一致："
            f"expected base {'-' if conveyor_direction < 0 else '+'}{conveyor_axis}, "
            f"measured [{vx*1000:.2f}, {vy*1000:.2f}, "
            f"{vz*1000:.2f}] mm/s；拒绝这次两帧测量")
    lateral_limit = max(max_cross_axis_speed_m_s, 0.35 * abs(axis_velocity))
    if cross_axis_speed > lateral_limit:
        raise RuntimeError(
            "RGB-D 速度方向与传送带不一致："
            f"expected base {'-' if conveyor_direction < 0 else '+'}{conveyor_axis}, "
            f"measured [{vx*1000:.2f}, {vy*1000:.2f}, "
            f"{vz*1000:.2f}] mm/s；拒绝这次两帧测量")
    return {
        "state": "moving",
        "axis": conveyor_axis,
        "direction": conveyor_direction,
        "axis_speed_m_s": abs(axis_velocity),
        "horizontal_speed_m_s": horizontal_speed,
        "cross_axis_speed_m_s": cross_axis_speed,
    }


def conveyor_motion_metrics(first_pose, second_pose, dt_s):
    """Summarize conveyor motion from two object poses in the A7 base frame."""
    dt_s = float(dt_s)
    if not math.isfinite(dt_s) or dt_s <= 0.0:
        raise ValueError("conveyor motion interval must be positive and finite")
    first_position = np.asarray(first_pose, dtype=float)[:3, 3]
    second_position = np.asarray(second_pose, dtype=float)[:3, 3]
    displacement = second_position - first_position
    velocity = displacement / dt_s
    if not np.isfinite(displacement).all() or not np.isfinite(velocity).all():
        raise ValueError("conveyor displacement and velocity must be finite")

    # The A7 base Z axis is vertical for this setup.  Report both the full
    # 3-D motion and the horizontal belt motion; the latter is the useful
    # conveyor speed when depth fitting has a small frame-to-frame bias.
    horizontal_velocity = velocity.copy()
    horizontal_velocity[2] = 0.0
    horizontal_speed = float(np.linalg.norm(horizontal_velocity))
    speed_3d = float(np.linalg.norm(velocity))
    if horizontal_speed > 1e-9:
        horizontal_direction = (horizontal_velocity / horizontal_speed).tolist()
        dominant_axis = ("x" if abs(horizontal_velocity[0]) >= abs(horizontal_velocity[1])
                         else "y")
    else:
        horizontal_direction = [0.0, 0.0, 0.0]
        dominant_axis = None
    return {
        "motion_frame_interval_s": dt_s,
        "displacement_base_m": displacement.tolist(),
        "velocity_world_m_s": velocity.tolist(),
        "velocity_mm_s": (velocity * 1000.0).tolist(),
        "conveyor_speed_xy_m_s": horizontal_speed,
        "conveyor_speed_xy_mm_s": horizontal_speed * 1000.0,
        "speed_3d_m_s": speed_3d,
        "horizontal_direction_base": horizontal_direction,
        "dominant_belt_axis": dominant_axis,
    }


def observation_stamp_seconds(observation):
    """Return the RGB-D sensor timestamp, or None for legacy observations."""
    try:
        stamp_ns = int(observation[1].get("stamp_ns"))
    except (AttributeError, TypeError, ValueError):
        return None
    return stamp_ns / 1e9 if stamp_ns > 0 else None


def motion_reference_pose(observation):
    """Return a translation-only pose used for conveyor motion estimation."""
    pose = np.asarray(observation[0], dtype=float)
    evidence = observation[1] if len(observation) > 1 else {}
    center = evidence.get("component_center_base_m") if isinstance(evidence, dict) else None
    if center is not None:
        center = np.asarray(center, dtype=float)
        if center.shape == (3,) and np.isfinite(center).all():
            reference = np.eye(4)
            reference[:3, 3] = center
            return reference
    return pose


def estimate_two_frame_motion(args, observe, observe_fast=None):
    """Estimate motion, using a fast center-only second frame when available.

    The first frame is a full CAD fit and supplies object orientation.  The
    second frame only tracks the RGB-D component center, avoiding a second
    expensive CAD fit while the object is moving.  The returned object pose
    keeps the first frame's CAD orientation and translates it by the measured
    component displacement.
    """
    first = observe()
    first_wall_time = time.monotonic()
    if not args.dynamic_scene:
        return first[0], np.zeros(3), first, None

    wait_s = max(0.0, args.motion_observation_interval)
    if wait_s > 0.0:
        time.sleep(wait_s)
    second = (observe_fast or observe)()
    second_wall_time = time.monotonic()
    first_sensor_time = observation_stamp_seconds(first)
    second_sensor_time = observation_stamp_seconds(second)
    if first_sensor_time is not None and second_sensor_time is not None:
        dt = second_sensor_time - first_sensor_time
        timing_source = "rgbd_stamp_ns"
    else:
        dt = second_wall_time - first_wall_time
        timing_source = "wall_clock_fallback"
    if dt <= 1e-4:
        raise RuntimeError("两帧 RGB-D 时间间隔过小，无法估计物体速度")
    max_interval = float(getattr(args, "max_motion_interval", 2.0))
    if math.isfinite(max_interval) and dt > max_interval:
        raise RuntimeError(
            f"两帧 RGB-D 间隔过长：{dt:.3f} s > {max_interval:.3f} s；"
            "当前管道可能已离开视野，拒绝用不同管件计算速度")

    first_motion_pose = motion_reference_pose(first)
    second_motion_pose = motion_reference_pose(second)
    motion = conveyor_motion_metrics(first_motion_pose, second_motion_pose, dt)
    velocity = np.asarray(motion["velocity_world_m_s"], dtype=float)
    speed = float(motion["speed_3d_m_s"])
    if not np.all(np.isfinite(velocity)) or speed > args.max_object_speed:
        raise RuntimeError(
            f"RGB-D 推算物体速度异常：{speed:.3f} m/s；请检查两帧配准和相机视野")
    classify_conveyor_velocity(
        velocity,
        min_motion_speed_m_s=float(getattr(args, "min_motion_speed_mm_s", 5.0)) / 1000.0,
        max_cross_axis_speed_m_s=float(
            getattr(args, "max_cross_axis_speed_mm_s", 8.0)) / 1000.0,
        conveyor_axis=getattr(args, "conveyor_axis", "y"),
        conveyor_direction=getattr(args, "conveyor_direction", 1),
    )

    # Shift the fitted first-frame object pose by the component displacement.
    # This keeps CAD orientation/origin semantics while aligning the target to
    # the second RGB-D observation used for the velocity estimate.
    observed_pose = np.asarray(first[0], dtype=float).copy()
    observed_pose[:3, 3] += (second_motion_pose[:3, 3] - first_motion_pose[:3, 3])
    evidence = dict(second[1])
    evidence.update({
        "dynamic_scene": True,
        "motion_timing_source": timing_source,
        "estimated_velocity_world_m_s": velocity.tolist(),
        "estimated_speed_m_s": speed,
        "first_object_pose_world": np.asarray(first[0]).tolist(),
        "second_object_pose_world": np.asarray(second[0]).tolist(),
        "first_motion_reference_world": np.asarray(first_motion_pose).tolist(),
        "second_motion_reference_world": np.asarray(second_motion_pose).tolist(),
        "motion_measurement_method": second[1].get(
            "speed_measurement_method", "rgbd_component_median"),
    })
    evidence.update(motion)
    print("[conveyor] " + json.dumps({
        "timing_source": timing_source,
        "frame_interval_s": motion["motion_frame_interval_s"],
        "displacement_m": motion["displacement_base_m"],
        "velocity_base_m_s": motion["velocity_world_m_s"],
        "speed_xy_m_s": motion["conveyor_speed_xy_m_s"],
        "speed_xy_mm_s": motion["conveyor_speed_xy_mm_s"],
        "speed_3d_m_s": motion["speed_3d_m_s"],
        "dominant_belt_axis": motion["dominant_belt_axis"],
    }, ensure_ascii=False), flush=True)
    # Use the second RGB-D image for the preview, but retain the first CAD fit
    # as the fit evidence because the second frame intentionally skipped CAD
    # fitting.
    latest_fit = first[5] if first[5] is not None else second[5]
    latest = (observed_pose, evidence, second[2], second[3], second[4], latest_fit)
    return observed_pose, velocity, latest, dt


def wait_for_object_observation(observe, timeout_s, retry_interval_s, *, verbose=True):
    """Wait until the RGB-D pipeline can see and fit the target object.

    A moving conveyor may be empty when the arm first reaches its recorded
    pose.  Perception failures during that interval are expected and are
    retried; a persistent failure still raises with the last underlying error
    after the configured timeout.
    """
    started = time.monotonic()
    attempts = 0
    while True:
        attempts += 1
        try:
            result = observe()
            if verbose:
                print(f"[perception] object visible after {attempts} attempt(s); "
                      f"waited {time.monotonic() - started:.2f} s", flush=True)
            return result
        except Exception as exc:  # noqa: BLE001 - empty belt is expected while waiting
            # Configuration/calibration errors are permanent for this run.
            # Retrying them makes a bad camera setup look like an empty belt
            # and hides the useful diagnostic behind the timeout message.
            if isinstance(exc, ValueError):
                raise
            elapsed = time.monotonic() - started
            if timeout_s is not None and elapsed >= timeout_s:
                raise RuntimeError(
                    f"等待管道进入相机视野超时（{timeout_s:.1f} s）；"
                    f"最后一次感知错误：{exc}") from exc
            if attempts == 1 or attempts % 10 == 0:
                if verbose:
                    if timeout_s is None:
                        print(f"[perception] 尚未看到管道，继续等待：{exc} "
                              f"(elapsed={elapsed:.1f} s)", flush=True)
                    else:
                        print(f"[perception] 尚未看到管道，继续等待：{exc} "
                              f"({elapsed:.1f}/{timeout_s:.1f} s)", flush=True)
            if timeout_s is None:
                sleep_s = retry_interval_s
            else:
                sleep_s = min(retry_interval_s, max(0.0, timeout_s - elapsed))
            time.sleep(sleep_s)


def object_pose_from_library_palm(T_base_palm, candidate):
    """Recover the object pose represented by a library palm target."""
    T_object_palm = np.eye(4)
    T_object_palm[:3, :3] = planner.quat_wxyz_to_matrix(
        candidate["quaternion_object_wxyz"])
    T_object_palm[:3, 3] = np.asarray(candidate["position_object_m"], dtype=float)
    return np.asarray(T_base_palm, dtype=float) @ np.linalg.inv(T_object_palm)


def plan_library_grasp(args, arm, Pose, current, limits, T_base_object,
                       library, object_data, motion_velocity=None,
                       observed_object_pose=None):
    """Find a continuous pregrasp -> grasp -> lift IK solution.

    The object pose is supplied by the caller, so this function can be reused
    after a fresh RGB-D observation without restarting the robot or rebuilding
    the grasp library.  The two-stage search keeps the expensive full IK calls
    limited to candidates whose pregrasp is already reachable.
    """
    planning_started = time.monotonic()
    motion_velocity = (np.asarray(motion_velocity, dtype=float)
                       if motion_velocity is not None else np.zeros(3))
    min_motion_speed = float(getattr(args, "min_motion_speed_mm_s", 5.0)) / 1000.0
    # Classify motion from the configured conveyor-axis component instead of
    # the full 3-D norm.  This keeps a stopped belt in the static t=0 branch
    # even when the depth estimate jitters.
    velocity_classification = classify_conveyor_velocity(
        motion_velocity,
        min_motion_speed_m_s=min_motion_speed,
        max_cross_axis_speed_m_s=float(
            getattr(args, "max_cross_axis_speed_mm_s", 8.0)) / 1000.0,
        conveyor_axis=getattr(args, "conveyor_axis", "y"),
        conveyor_direction=getattr(args, "conveyor_direction", 1),
    )
    conveyor_axis_speed = float(velocity_classification["axis_speed_m_s"])
    motion_is_real = velocity_classification["state"] == "moving"
    intersection_enabled = (bool(getattr(args, "dynamic_scene", False))
                            and motion_is_real)
    prediction_horizon = float(getattr(args, "motion_prediction_horizon", 0.0))
    intersection_tolerance = 0.12
    intercept_spatial_tolerance = 0.005
    intercept_palm_x = getattr(args, "intercept_palm_x", None)
    intercept_palm_xy = getattr(args, "intercept_palm_xy", None)
    if intercept_palm_x is not None and intercept_palm_xy is not None:
        raise ValueError("--intercept-palm-x 与 --intercept-palm-xy 只能选一个")
    intercept_x_range = None
    intercept_y_range = None
    if intercept_palm_xy is not None:
        values = np.asarray(intercept_palm_xy, dtype=float).reshape(-1)
        if values.shape != (4,) or not np.isfinite(values).all():
            raise ValueError("intercept_palm_xy must be finite [x_min,x_max,y_min,y_max]")
        x_min, x_max, y_min, y_max = map(float, values)
        if not x_min < x_max or not y_min < y_max:
            raise ValueError("intercept_palm_xy must satisfy x_min<x_max and y_min<y_max")
        intercept_x_range = (x_min, x_max)
        intercept_y_range = (y_min, y_max)
    elif intercept_palm_x is not None:
        intercept_palm_x = float(intercept_palm_x)
        if not math.isfinite(intercept_palm_x):
            raise ValueError("intercept_palm_x must be finite")
        intercept_x_range = (intercept_palm_x, intercept_palm_x)
    # The same command line is used for both belt states.  Once the measured
    # speed says the belt is static, ignore the dynamic interception corridor
    # and return to the normal full-library static search.
    intercept_mode = bool(intercept_x_range is not None and intersection_enabled)
    conveyor_axis = getattr(args, "conveyor_axis", "y")
    conveyor_direction = int(getattr(args, "conveyor_direction", 1))
    conveyor_axis_index = {"x": 0, "y": 1}[conveyor_axis]
    if conveyor_axis == "y" and intercept_palm_x is not None:
        raise ValueError(
            "传送带沿 base y 运动时，请用 --intercept-palm-xy 指定 x/y 拦截区域；"
            "--intercept-palm-x 只适用于 base x 运动")
    # The range along the conveyor is used to compute contact time. The other
    # range is only an empirical reachability corridor and must never be the
    # sole reason to discard the whole ten-candidate portfolio.
    intercept_motion_range = (
        intercept_y_range if conveyor_axis == "y" else intercept_x_range)
    intercept_cross_range = (
        intercept_x_range if conveyor_axis == "y" else intercept_y_range)
    intercept_cross_filter_enabled = bool(
        intercept_mode and intersection_enabled and intercept_cross_range is not None
    )
    # Keep only the configured conveyor-axis component for interception. Small
    # RGB-D perpendicular components are measurement noise.
    intercept_velocity = motion_velocity.copy()
    if intercept_mode and intersection_enabled:
        if abs(float(intercept_velocity[conveyor_axis_index])) < 1e-5:
            raise RuntimeError(
                f"拦截模式要求传送带在 base {conveyor_axis} 方向有可测速度")
        intercept_velocity[:] = 0.0
        intercept_velocity[conveyor_axis_index] = motion_velocity[conveyor_axis_index]
        if conveyor_direction * intercept_velocity[conveyor_axis_index] <= 0.0:
            raise RuntimeError(
                f"拦截模式要求管道沿 base {'-' if conveyor_direction < 0 else '+'}"
                f"{conveyor_axis} 移动，当前速度={intercept_velocity[conveyor_axis_index]:.4f} m/s")
    # In a moving scene, use the second measured frame for the first IK probe.
    # A fixed future horizon can move every candidate outside the workspace
    # before the arrival-time refinement has a chance to run.
    ik_object_pose = (
        np.asarray(observed_object_pose, dtype=float)
        if intersection_enabled and observed_object_pose is not None
        else np.asarray(T_base_object, dtype=float)
    )
    if ik_object_pose.shape != (4, 4) or not np.isfinite(ik_object_pose).all():
        raise ValueError("observed_object_pose/T_base_object must be a finite 4x4 transform")

    # Build the interception-feasible pose pool before selecting the first ten
    # candidates.  Previously selection happened over the whole object-centric
    # library and the XY corridor was checked only inside the IK loop. That
    # made a diverse shortlist possible, but it could contain ten poses that
    # were all outside the current robot interception area.
    intercept_plans = {}
    selection_candidates = list(library["candidates"])
    if intercept_mode and intersection_enabled:
        if intercept_motion_range is None:
            raise RuntimeError(
                "动态拦截需要沿传送带方向的范围；请提供 --intercept-palm-xy")
        max_intercept_time = float(getattr(args, "intercept_max_time", 6.0))

        def build_intercept_pool(require_cross_range):
            pool = []
            plans = {}
            for candidate in library["candidates"]:
                candidate_id = candidate.get("candidate_id")
                current_palm = next(planner.library_poses(
                    ik_object_pose, {**library, "candidates": [candidate]}, object_data))[1]
                current_axis = float(current_palm[conveyor_axis_index, 3])
                current_cross = float(current_palm[1 - conveyor_axis_index, 3])
                if (require_cross_range and intercept_cross_range is not None
                        and not intercept_cross_range[0] <= current_cross <= intercept_cross_range[1]):
                    continue
                if (conveyor_direction > 0
                        and current_axis > intercept_motion_range[1] + intersection_tolerance):
                    continue
                if (conveyor_direction < 0
                        and current_axis < intercept_motion_range[0] - intersection_tolerance):
                    continue
                target_axis = min(max(current_axis, intercept_motion_range[0]),
                                  intercept_motion_range[1])
                contact_time = (target_axis - current_axis) / float(
                    intercept_velocity[conveyor_axis_index])
                if contact_time < -intersection_tolerance or contact_time > max_intercept_time:
                    continue
                contact_time = max(0.0, contact_time)
                candidate_object_pose = np.asarray(ik_object_pose, dtype=float).copy()
                candidate_object_pose[:3, 3] += intercept_velocity * contact_time
                future_palm = next(planner.library_poses(
                    candidate_object_pose,
                    {**library, "candidates": [candidate]}, object_data))[1]
                future_xy = np.asarray(future_palm[:2, 3], dtype=float)
                if (intercept_x_range is not None
                        and (conveyor_axis == "x" or require_cross_range)
                        and not (intercept_x_range[0] - intercept_spatial_tolerance
                                 <= future_xy[0]
                                 <= intercept_x_range[1] + intercept_spatial_tolerance)):
                    continue
                if (intercept_y_range is not None
                        and (conveyor_axis == "y" or require_cross_range)
                        and not (intercept_y_range[0] - intercept_spatial_tolerance
                                 <= future_xy[1]
                                 <= intercept_y_range[1] + intercept_spatial_tolerance)):
                    continue
                pool.append(candidate)
                plans[candidate_id] = (candidate_object_pose, contact_time)
            return pool, plans

        selection_candidates, intercept_plans = build_intercept_pool(
            require_cross_range=intercept_cross_range is not None)
        if not selection_candidates and intercept_cross_range is not None:
            # The XY corridor is a practical reachability hint. If calibration
            # or the current object estimate puts every candidate just outside
            # its lateral edge, keep the time-axis constraint and let IK decide
            # instead of silently declaring the whole library impossible.
            selection_candidates, intercept_plans = build_intercept_pool(
                require_cross_range=False)
            print("[intercept] 严格 XY 拦截区没有候选；已放宽横向边界，"
                  "保留传送带方向和时间窗后再交给 IK", flush=True)
        if not selection_candidates:
            raise RuntimeError(
                "library 中没有候选 palm 位姿能在当前 XY 拦截区和时间窗内到达；"
                "请检查拦截区域、传送带速度或 --intercept-max-time")
        intercept_cross_filter_enabled = False
        print(f"[intercept] pose pool={len(selection_candidates)}/"
              f"{len(library['candidates'])}；已先按 XY 区域和到达时间筛选，"
              "再选择首轮候选", flush=True)
    elif intercept_mode:
        # A stopped belt is the t=0 special case of interception.  When an
        # explicit XY corridor is provided, apply it to the current pose too;
        # otherwise the planner would silently return to all 659 candidates
        # and defeat the purpose of the configured reachable area.
        static_pool = []
        static_plans = {}
        for candidate in library["candidates"]:
            candidate_id = candidate.get("candidate_id")
            current_palm = next(planner.library_poses(
                ik_object_pose, {**library, "candidates": [candidate]}, object_data))[1]
            current_xy = np.asarray(current_palm[:2, 3], dtype=float)
            if intercept_x_range is not None and not (
                    intercept_x_range[0] - intercept_spatial_tolerance
                    <= current_xy[0]
                    <= intercept_x_range[1] + intercept_spatial_tolerance):
                continue
            if intercept_y_range is not None and not (
                    intercept_y_range[0] - intercept_spatial_tolerance
                    <= current_xy[1]
                    <= intercept_y_range[1] + intercept_spatial_tolerance):
                continue
            static_pool.append(candidate)
            static_plans[candidate_id] = (np.asarray(ik_object_pose, dtype=float), 0.0)
        if not static_pool:
            raise RuntimeError(
                "静态 t=0 时没有 library palm 位姿落在当前 XY 拦截区内；"
                "请检查物体位置、标定或 --intercept-palm-xy")
        selection_candidates = static_pool
        intercept_plans = static_plans
        intercept_cross_filter_enabled = False
        print(f"[intercept] pose pool={len(selection_candidates)}/"
              f"{len(library['candidates'])}；静态 t=0 已按当前 XY 区域筛选，"
              "再选择首轮候选", flush=True)
    recommended = set(library.get("recommended_candidate_ids", []))
    initial_limit = int(args.candidate_limit)
    initial_candidates = planner.select_grasp_candidates(
        selection_candidates,
        initial_limit,
        recommended,
        args.candidate_selection,
    )
    fallback_enabled = bool(getattr(args, "candidate_fallback", True)) and initial_limit > 0
    if fallback_enabled and len(initial_candidates) < len(selection_candidates):
        # Keep the first pass small for moving scenes, but retain the complete
        # interception-feasible tail so widening does not leave the XY region.
        ranked_tail = planner.select_grasp_candidates(
            selection_candidates, 0, recommended, "ranked")
        initial_ids = {candidate.get("candidate_id") for candidate in initial_candidates}
        cand = initial_candidates + [
            candidate for candidate in ranked_tail
            if candidate.get("candidate_id") not in initial_ids
        ]
    else:
        cand = initial_candidates
    if intercept_cross_filter_enabled:
        initial_cross_inside = 0
        for candidate in initial_candidates:
            _, palm, _ = next(planner.library_poses(
                ik_object_pose, {**library, "candidates": [candidate]}, object_data))
            palm_cross = float(palm[1 - conveyor_axis_index, 3])
            if intercept_cross_range[0] <= palm_cross <= intercept_cross_range[1]:
                initial_cross_inside += 1
        if initial_cross_inside == 0:
            intercept_cross_filter_enabled = False
            print("[intercept] 首轮候选没有一个落入横向拦截区；"
                  "自动放宽横向硬过滤，保留时间拦截并交给 IK 判断",
                  flush=True)
    print(f"[plan] initial shortlist={len(initial_candidates)}/{len(selection_candidates)} "
          f"(library={len(library['candidates'])}); "
          f"search pool={len(cand)}; pregrasp shortlist={args.ik_shortlist_size}; "
          f"selection={args.candidate_selection}; fallback={fallback_enabled}; "
          f"groups={json.dumps(planner.candidate_group_counts(initial_candidates), ensure_ascii=False)}",
          flush=True)
    if intercept_mode:
        sign_text = "-" if conveyor_direction < 0 else "+"
        mode_text = (f"moving {sign_text}{conveyor_axis}"
                     if intersection_enabled else "static t=0")
        if intercept_y_range is None:
            print(f"[intercept] {mode_text}；目标 palm x={intercept_x_range[0]:.3f} m", flush=True)
        else:
            region_role = "动态拦截筛选区" if intersection_enabled else "静态 t=0 筛选区"
            print(f"[intercept] {mode_text}；{region_role} "
                  f"x=[{intercept_x_range[0]:.3f},{intercept_x_range[1]:.3f}] m；"
                  f"y=[{intercept_y_range[0]:.3f},{intercept_y_range[1]:.3f}] m",
                  flush=True)
        if not intersection_enabled:
            speed_text = (f"{conveyor_axis_speed * 1000.0:.2f} mm/s"
                          if math.isfinite(conveyor_axis_speed) else "unknown")
            print(f"[intercept] conveyor-{conveyor_axis} speed={speed_text} "
                  f"< {min_motion_speed * 1000.0:.2f} mm/s；静态 t=0，"
                  "保留候选并由 IK 判断可达性", flush=True)
    diagnostics = {"tested": 0, "pregrasp_ik_fail": 0, "pregrasp_solved": 0,
                   "pregrasp_seed_fallback": 0,
                   "grasp_ik_fail": 0, "lift_ik_fail": 0,
                   "full_ik_evaluated": 0, "over_joint_delta": 0,
                   "intersection_refinements": 0,
                   "intercept_time_reject": 0,
                   "intercept_y_reject": 0,
                   "early_stop": bool(args.ik_early_stop)}

    def shift_record(item, delta_t):
        """Move all candidate targets by the measured conveyor motion."""
        velocity = intercept_velocity if intercept_mode else motion_velocity
        delta = velocity * float(delta_t)
        shifted = dict(item)
        for name in ("T_pre", "T_palm", "T_lift"):
            shifted[name] = np.asarray(item[name], dtype=float).copy()
            shifted[name][:3, 3] += delta
        shifted["T_pre_tcp"] = planner.palm_to_sdk_tcp_pose(
            shifted["T_pre"], args.side, args.tcp)
        shifted["T_grasp_tcp"] = planner.palm_to_sdk_tcp_pose(
            shifted["T_palm"], args.side, args.tcp)
        shifted["T_lift_tcp"] = planner.palm_to_sdk_tcp_pose(
            shifted["T_lift"], args.side, args.tcp)
        return shifted

    def solve_full(item):
        """Solve grasp/lift after the pregrasp has been solved."""
        grasp_target, grasp_ik = get_pose_ik(
            arm, Pose, item["T_grasp_tcp"], item["q_pre"], limits)
        if grasp_ik is None:
            diagnostics["grasp_ik_fail"] += 1
            return None
        _, q_grasp, grasp_pe, grasp_re, _ = grasp_ik
        lift_target, lift_ik = get_pose_ik(
            arm, Pose, item["T_lift_tcp"], q_grasp, limits)
        if lift_ik is None:
            diagnostics["lift_ik_fail"] += 1
            return None
        _, q_lift, lift_pe, lift_re, _ = lift_ik
        return grasp_target, q_grasp, grasp_pe, grasp_re, lift_target, q_lift, lift_pe, lift_re

    def refine_record(item):
        """Solve grasp/lift and align the target time with estimated arrival."""
        diagnostics["full_ik_evaluated"] += 1
        c = item["candidate"]
        solved = solve_full(item)
        if solved is None:
            return None
        (grasp_target, q_grasp, grasp_pe, grasp_re, lift_target, q_lift,
         lift_pe, lift_re) = solved

        # A fixed prediction horizon is only an initial guess.  For a moving
        # object, shift this candidate once so the object's predicted contact
        # time matches current->pregrasp->grasp travel time.
        if intersection_enabled:
            elapsed = time.monotonic() - planning_started
            travel_s = (estimate_joint_motion_seconds(current, item["q_pre"], args.velocity)
                        + estimate_joint_motion_seconds(item["q_pre"], q_grasp, args.velocity))
            arrival_s = elapsed + travel_s
            target_s = float(item.get("contact_time_s", prediction_horizon))
            time_error = arrival_s - target_s
            if abs(time_error) > intersection_tolerance and math.isfinite(arrival_s):
                shifted = shift_record(item, time_error)
                shifted["contact_time_s"] = arrival_s
                pre_seed = item["q_pre"]
                pre_target, pre_ik = get_pose_ik(
                    arm, Pose, shifted["T_pre_tcp"], pre_seed, limits)
                if pre_ik is not None:
                    _, q_pre, pre_pe, pre_re, _ = pre_ik
                    shifted["pre_target"] = pre_target
                    shifted["q_pre"] = q_pre
                    shifted["pre_delta"] = max(abs(a-b) for a, b in zip(current, q_pre))
                    shifted["pre_residual"] = float(pre_pe + .25 * pre_re)
                    shifted_solved = solve_full(shifted)
                    if shifted_solved is not None:
                        item = shifted
                        (grasp_target, q_grasp, grasp_pe, grasp_re, lift_target,
                         q_lift, lift_pe, lift_re) = shifted_solved
                        diagnostics["intersection_refinements"] += 1

        deltas = [item["pre_delta"],
                  max(abs(a-b) for a, b in zip(item["q_pre"], q_grasp)),
                  max(abs(a-b) for a, b in zip(q_grasp, q_lift))]
        if max(deltas) > args.max_joint_delta:
            diagnostics["over_joint_delta"] += 1
        score = sum(deltas) + float(grasp_pe + lift_pe)
        contact_time_s = (float(item.get("contact_time_s", 0.0))
                          if intersection_enabled else 0.0)
        contact_deadline = (planning_started + contact_time_s
                            if intersection_enabled else None)
        return (score, c, item["T_pre"], item["T_palm"], item["T_lift"],
                item["pre_target"], grasp_target, lift_target,
                item["q_pre"], q_grasp, q_lift, deltas,
                contact_time_s, contact_deadline)

    pregrasp_records = []
    pregrasp_seed_cache = []
    for c in cand:
        # In interception mode every candidate gets a candidate-specific object
        # pose.  We choose the future time at which that candidate's palm lies
        # on the configured base-X interception plane.  This concentrates the
        # ten-pose portfolio in the robot's reachable front corridor instead of
        # testing all poses at the pipe's current (often unreachable) position.
        candidate_object_pose = ik_object_pose
        contact_time_s = 0.0
        if intercept_mode and c.get("candidate_id") in intercept_plans:
            candidate_object_pose, contact_time_s = intercept_plans[c["candidate_id"]]
        elif intercept_mode:
            _, current_palm, _ = next(planner.library_poses(
                ik_object_pose, {**library, "candidates": [c]}, object_data))
            current_palm_x = float(current_palm[0, 3])
            current_palm_y = float(current_palm[1, 3])
            current_palm_axis = float(current_palm[conveyor_axis_index, 3])
            current_palm_cross = float(current_palm[1 - conveyor_axis_index, 3])
            if (intercept_cross_filter_enabled
                    and not intercept_cross_range[0] <= current_palm_cross <= intercept_cross_range[1]):
                diagnostics["intercept_y_reject"] += 1
                continue
            if not intersection_enabled:
                # Static is the t=0 special case of interception.  There is
                # no future translation to predict, but the configured XY
                # rectangle is only a dynamic timing corridor, not a measured
                # robot reachability boundary.  Keep every selected candidate
                # at the current object pose and let the real pregrasp IK
                # decide reachability.  Otherwise a guessed rectangle can
                # discard most of the ten-pose portfolio before IK is tried.
                contact_time_s = 0.0
            else:
                if intercept_motion_range is None:
                    raise RuntimeError(
                        "动态拦截需要沿传送带方向的范围；请提供 --intercept-palm-xy")
                # If the palm is already inside the rectangle, use its current
                # coordinate. Otherwise target the upstream boundary so the
                # arm has time to move into the interception corridor.
                target_palm_axis = min(max(current_palm_axis,
                                           intercept_motion_range[0]),
                                       intercept_motion_range[1])
                if (conveyor_direction > 0
                        and current_palm_axis > intercept_motion_range[1] + intersection_tolerance):
                    diagnostics["intercept_time_reject"] += 1
                    continue
                if (conveyor_direction < 0
                        and current_palm_axis < intercept_motion_range[0] - intersection_tolerance):
                    diagnostics["intercept_time_reject"] += 1
                    continue
                delta_axis = target_palm_axis - current_palm_axis
                contact_time_s = delta_axis / float(intercept_velocity[conveyor_axis_index])
                max_intercept_time = float(getattr(args, "intercept_max_time", 6.0))
                if contact_time_s < -intersection_tolerance or contact_time_s > max_intercept_time:
                    diagnostics["intercept_time_reject"] += 1
                    continue
                contact_time_s = max(0.0, contact_time_s)
                candidate_object_pose = np.asarray(ik_object_pose, dtype=float).copy()
                candidate_object_pose[:3, 3] += intercept_velocity * contact_time_s

        pose_iter = planner.library_poses(
            candidate_object_pose, {**library, "candidates": [c]}, object_data)
        _, T_palm, outward = next(pose_iter)
        diagnostics["tested"] += 1
        if fallback_enabled and diagnostics["tested"] == len(initial_candidates) + 1:
            print(
                f"[plan] initial shortlist exhausted ({len(initial_candidates)}); "
                f"widening IK search to {len(cand)} candidates",
                flush=True,
            )
        if diagnostics["tested"] % 50 == 0:
            print(f"[plan] IK search progress: {diagnostics['tested']}/{len(cand)}", flush=True)
        # First solve at the candidate-specific interception pose.  Without
        # interception mode this is the measured second-frame pose; the normal
        # moving-scene arrival-time refinement remains active below.
        T_pre = T_palm.copy()
        T_pre[:3, 3] += args.pregrasp_distance * outward
        T_lift = T_palm.copy()
        T_lift[:3, 3] += np.array([0., 0., args.lift_height])
        T_pre_tcp = planner.palm_to_sdk_tcp_pose(T_pre, args.side, args.tcp)
        T_grasp_tcp = planner.palm_to_sdk_tcp_pose(T_palm, args.side, args.tcp)
        T_lift_tcp = planner.palm_to_sdk_tcp_pose(T_lift, args.side, args.tcp)
        pre_seed = nearest_cached_seed(T_pre, pregrasp_seed_cache, current)
        pre_target, pre_ik = get_pose_ik(arm, Pose, T_pre_tcp, pre_seed, limits)
        if (pre_ik is None
                and np.any(np.asarray(pre_seed) != np.asarray(current))):
            diagnostics["pregrasp_seed_fallback"] += 1
            pre_target, pre_ik = get_pose_ik(arm, Pose, T_pre_tcp, current, limits)
        if pre_ik is None:
            diagnostics["pregrasp_ik_fail"] += 1
            continue
        _, q_pre, pre_pe, pre_re, _ = pre_ik
        diagnostics["pregrasp_solved"] += 1
        pregrasp_seed_cache.append((np.asarray(T_pre[:3, 3], dtype=float), q_pre))
        pre_delta = max(abs(a-b) for a, b in zip(current, q_pre))
        pregrasp_records.append({
            "candidate": c,
            "T_pre": T_pre,
            "T_palm": T_palm,
            "T_lift": T_lift,
            "T_pre_tcp": T_pre_tcp,
            "T_grasp_tcp": T_grasp_tcp,
            "T_lift_tcp": T_lift_tcp,
            "pre_target": pre_target,
            "q_pre": q_pre,
            "pre_delta": pre_delta,
            "pre_residual": float(pre_pe + .25 * pre_re),
            "contact_time_s": contact_time_s,
        })

        # The candidates are already ordered by the library's recommended and
        # validated priority. In the moving-scene path, stop as soon as one
        # complete candidate is available instead of solving the whole library.
        if args.ik_early_stop:
            early_row = refine_record(pregrasp_records[-1])
            if early_row is not None:
                planning_elapsed = time.monotonic() - planning_started
                print("[plan] early-stop: first complete pregrasp→grasp→lift "
                      f"candidate found after {diagnostics['tested']} pregrasp IK calls", flush=True)
                print("[plan] IK timing:", json.dumps({
                    "seconds": round(planning_elapsed, 3),
                    "initial_candidate_count": len(initial_candidates),
                    "search_pool_count": len(cand),
                    "candidate_count": diagnostics["tested"],
                    "pregrasp_ik_calls": diagnostics["tested"],
                    "fallback_enabled": fallback_enabled,
                    "full_ik_candidates": diagnostics["full_ik_evaluated"],
                    "total_ik_calls_upper_bound": diagnostics["tested"] +
                        2 * diagnostics["full_ik_evaluated"],
                    "pregrasp_solved": diagnostics["pregrasp_solved"],
                    "pregrasp_seed_fallback": diagnostics["pregrasp_seed_fallback"],
                    "intersection_refinements": diagnostics["intersection_refinements"],
                    "intercept_time_reject": diagnostics["intercept_time_reject"],
                    "intercept_y_reject": diagnostics["intercept_y_reject"],
                    "early_stop": True,
                }, ensure_ascii=False), flush=True)
                return early_row, diagnostics, len(cand), planning_elapsed

    pregrasp_records.sort(key=lambda item: (
        item["pre_delta"] + item["pre_residual"],
        item["pre_delta"],
    ))
    ranked = []
    if not args.ik_early_stop:
        refinement_budget = min(args.ik_shortlist_size, len(pregrasp_records))
        for item in pregrasp_records:
            if ranked and len(ranked) >= refinement_budget:
                break
            refined = refine_record(item)
            if refined is not None:
                ranked.append(refined)

    planning_elapsed = time.monotonic() - planning_started
    print("[plan] IK timing:", json.dumps({
        "seconds": round(planning_elapsed, 3),
        "candidate_count": len(cand),
        "initial_candidate_count": len(initial_candidates),
        "pregrasp_ik_calls": diagnostics["tested"],
        "full_ik_candidates": diagnostics["full_ik_evaluated"],
        "total_ik_calls_upper_bound": diagnostics["tested"] +
            2 * diagnostics["full_ik_evaluated"],
        "pregrasp_solved": diagnostics["pregrasp_solved"],
        "pregrasp_seed_fallback": diagnostics["pregrasp_seed_fallback"],
        "intersection_refinements": diagnostics["intersection_refinements"],
        "intercept_time_reject": diagnostics["intercept_time_reject"],
        "intercept_y_reject": diagnostics["intercept_y_reject"],
        "early_stop": False,
    }, ensure_ascii=False), flush=True)
    if not ranked:
        print("[plan] IK diagnostics:", json.dumps(diagnostics, ensure_ascii=False), flush=True)
        raise RuntimeError(
            "搜索过的 library 候选均未通过 pregrasp→grasp→lift 连续 IK；"
            "请检查目标位姿、臂侧、TCP、标定以及抓取库姿态")
    ranked.sort(key=lambda x: x[0])
    return ranked[0], diagnostics, len(cand), planning_elapsed


def run_conveyor_speed_measurement(args):
    """Measure belt speed from fast RGB-D component centers only."""
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    if calibration.get("camera", {}).get("frame_id") != args.camera_frame:
        raise RuntimeError("相机 frame 与标定文件不一致")
    T_base_camera = planner.load_transform(args.calibration, "T_base_camera")

    capture_args = SimpleNamespace(
        camera_name=args.camera_name,
        camera_timeout=args.camera_timeout,
        camera_frame=args.camera_frame,
        support_z=None,
        belt_bounds=None,
    )
    observation = lambda: observe_component_center(
        args, planner, T_base_camera, capture_args)
    wait_timeout = None if args.speed_monitor else args.object_wait_timeout
    while True:
        waited_observation = lambda: wait_for_object_observation(
            observation, wait_timeout, args.object_retry_interval,
            verbose=False)

        first_wall = time.monotonic()
        first = waited_observation()
        if args.motion_observation_interval > 0.0:
            time.sleep(args.motion_observation_interval)
        second = waited_observation()
        second_wall = time.monotonic()

        first_sensor = observation_stamp_seconds(first)
        second_sensor = observation_stamp_seconds(second)
        if first_sensor is not None and second_sensor is not None:
            dt = second_sensor - first_sensor
            timing_source = "rgbd_stamp_ns"
        else:
            dt = second_wall - first_wall
            timing_source = "wall_clock_fallback"
        if dt <= 1e-4:
            raise RuntimeError("两帧 RGB-D 时间间隔过小，无法测量传送带速度")

        motion = conveyor_motion_metrics(first[0], second[0], dt)
        if motion["speed_3d_m_s"] > args.max_object_speed:
            raise RuntimeError(
                f"RGB-D 推算传送带速度异常：{motion['speed_3d_m_s']:.3f} m/s；"
                "请检查两帧配准和相机视野")
        classify_conveyor_velocity(
            motion["velocity_world_m_s"],
            min_motion_speed_m_s=args.min_motion_speed_mm_s / 1000.0,
            max_cross_axis_speed_m_s=args.max_cross_axis_speed_mm_s / 1000.0,
            conveyor_axis=args.conveyor_axis,
            conveyor_direction=args.conveyor_direction,
        )
        displacement_mm = np.asarray(motion["displacement_base_m"], dtype=float) * 1000.0
        signed_axis = motion["dominant_belt_axis"]
        if signed_axis is not None:
            axis_index = {"x": 0, "y": 1}[signed_axis]
            signed_axis = ("-" if motion["velocity_world_m_s"][axis_index] < 0 else "+") + signed_axis
        else:
            signed_axis = "unknown"
        print(
            f"[speed-only] speed={motion['conveyor_speed_xy_mm_s']:.2f} mm/s; "
            f"direction=base_{signed_axis}; dt={motion['motion_frame_interval_s']:.3f} s; "
            f"displacement=[{displacement_mm[0]:.2f}, {displacement_mm[1]:.2f}, "
            f"{displacement_mm[2]:.2f}] mm",
            flush=True,
        )
        if not args.speed_monitor:
            return 0


def run(args):
    # Resolve user-provided paths before starting ROS/camera processes. This
    # also keeps old dn110mm-U009_grasp_library/... command lines working.
    args.library = planner.resolve_grasp_data_path(args.library, "library")
    args.object = planner.resolve_grasp_data_path(args.object, "object")
    with grasp_camera.session(args):
        if args.measure_conveyor_speed:
            return run_conveyor_speed_measurement(args)
        return run_grasp(args)


def run_grasp(args):
    if len(args.hand_close_percent) != 6 or any(not math.isfinite(v) or not 0 <= v <= 100 for v in args.hand_close_percent):
        raise ValueError("--hand-close-percent 必须是 6 个 0..100 之间的有限值")
    if not 1 <= args.hand_speed <= 255 or args.hand_timeout <= 0:
        raise ValueError("--hand-speed 必须在 1..255，--hand-timeout 必须为正")
    # rgbd-fast/rgbd-cad always show the final palm pose.  The motion mode is
    # selected later from the measured speed; only the green interception
    # corridor is conditional on the result being genuinely dynamic.
    rgbd_pose_preview = args.perception in ("rgbd-fast", "rgbd-cad")
    preview_required = bool(
        args.execute or args.show_palm_preview or rgbd_pose_preview)
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    if preview_required and not has_display:
        raise RuntimeError(
            "抓取执行需要 RGB palm pose 预览窗口；当前没有 DISPLAY/WAYLAND_DISPLAY，"
            "请在图形终端运行或先完成显示环境配置"
        )
    if not args.execute:
        print("[SAFETY] dry-run：只做识别和 IK，不使能、不运动。真机需显式 --execute。")
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    if calibration.get("independent_validation_passed") is not True:
        # This metadata is not currently emitted by calibrate_eye_to_hand.py.
        # Do not make its absence a permanent execution gate: use the existing
        # T_base_camera transform, while clearly warning that robot-frame targets
        # inherit its calibration error. Hardware motion still requires --execute
        # and the operator's in-process safety confirmations below.
        print(
            "[warning] 标定文件没有 independent_validation_passed=true；仍使用当前 T_base_camera。"
            "机器人坐标目标可能有偏差，请确认抓取区域、路径间隙并准备急停。",
            flush=True,
        )
    residuals = calibration.get("residuals", {})
    if residuals:
        trans_rms = residuals.get("translation_rms_m")
        rot_rms = residuals.get("rotation_rms_rad")
        if trans_rms is not None or rot_rms is not None:
            trans_text = f"{float(trans_rms) * 1000:.1f} mm" if trans_rms is not None else "n/a"
            rot_text = f"{math.degrees(float(rot_rms)):.2f} deg" if rot_rms is not None else "n/a"
            print(f"[calibration] saved residual RMS: translation={trans_text}, rotation={rot_text}", flush=True)
    if calibration.get("camera", {}).get("frame_id") != args.camera_frame:
        raise RuntimeError("相机 frame 与标定文件不一致")
    T_base_camera = planner.load_transform(args.calibration, "T_base_camera")
    library = json.loads(args.library.read_text(encoding="utf-8"))
    object_data = json.loads(args.object.read_text(encoding="utf-8"))
    if library.get("hand_side") != args.side:
        raise RuntimeError(f"抓取库 hand_side={library.get('hand_side')} 与 --side={args.side} 不匹配")
    if library.get("object_id") != object_data.get("object_id"):
        raise RuntimeError("抓取库与物体几何 ID 不匹配")
    if library.get("frames", {}).get("palm_frame") != "lh_hand_base_link (wrist_mount origin)":
        raise RuntimeError("抓取库 palm frame 不匹配")

    try:
        from linkerbot_arm import A7, Pose
    except ImportError as exc:
        raise RuntimeError("请 source ROS 2 并使用 linkerbot-arm-jazzy venv") from exc
    arm = A7(side=args.side, interface_name=args.can,
             tcp_offset=list(args.tcp), world_frame="urdf")
    enabled = False
    holding_object = False
    hand = None
    abort_state = {"requested": False, "signal": None}
    previous_handlers = {}

    def request_abort(signum, _frame):
        abort_state["requested"] = True
        abort_state["signal"] = signum
        raise KeyboardInterrupt

    try:
        for signum in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
            previous_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, request_abort)
        hand = connect_o6(args.side, args.hand_can)
        hand_angles = hand.get_angles(timeout=1.0)
        print(f"[hand] initial angles percent={np.round(hand_angles.percent, 1).tolist()}", flush=True)
        live_start = list(arm.get_angles())
        state_file, recorded_path = load_recorded_trajectory(args.start_state_csv)
        recorded_final = recorded_path[-1].tolist()
        limits = arm.get_joint_limits()
        nearest_index, nearest_error, bridge_delta, stage_waypoints = build_recorded_path_waypoints(
            live_start, recorded_path, args.max_joint_delta,
            args.simplify_tolerance, args.max_start_delta)
        for i, (low, high) in enumerate(limits):
            if np.any(stage_waypoints[:, i] < low) or np.any(stage_waypoints[:, i] > high):
                raise RuntimeError(f"CSV 回放路点第 {i+1} 关节超出 SDK 关节限位 [{low:.3f}, {high:.3f}] rad")
        print(f"[robot] live joints before staging: {np.round(live_start, 4).tolist()}", flush=True)
        print(f"[state] CSV trajectory: {state_file}; recorded={len(recorded_path)} samples; "
              f"nearest sample={nearest_index}; nearest error={nearest_error:.3f} rad; "
              f"bridge={bridge_delta:.3f} rad; replay waypoints={len(stage_waypoints)}; "
              f"final state={np.round(recorded_final, 4).tolist()}", flush=True)

        def stage_to_recorded_state():
            """Replay the CSV suffix from nearest sample to final state."""
            arm.set_velocities([args.velocity] * goto.NUM_JOINTS)
            arm.set_accelerations([args.acceleration] * goto.NUM_JOINTS)
            for idx, q_waypoint in enumerate(stage_waypoints, start=1):
                try:
                    arm.move_j(q_waypoint.tolist())
                except Exception:
                    if not holding_object:
                        try: arm.emergency_stop()
                        except Exception: pass
                    else:
                        print("[SAFETY] 可能正在承载物体；未发送可能导致掉落的自动急停，请立即现场接管。", flush=True)
                    raise
                wait_until_settled(arm, args.settle_timeout)
                measured = list(arm.get_angles())
                err = max(abs(float(a)-float(b)) for a,b in zip(measured, q_waypoint))
                print(f"[state] segment {idx}/{len(stage_waypoints)} joint error={err:.4f} rad", flush=True)
                if err > args.joint_tolerance:
                    raise RuntimeError(f"前往记录最终状态第 {idx} 段关节误差超限")
            measured = list(arm.get_angles())
            final_err = max(abs(float(a)-float(b)) for a,b in zip(measured, recorded_final))
            if final_err > args.joint_tolerance:
                raise RuntimeError(f"未到达 CSV 最终状态：最大关节误差 {final_err:.4f} rad")
            print("[state] 已按 CSV 轨迹正向回放到最终 state。", flush=True)
            return measured

        # Do not spend camera/IK time while the arm is still moving to the
        # recorded endpoint.  The target is allowed to enter the camera view
        # only after the arm is ready to reach it.
        if args.execute:
            ask("确认左臂到记录最终状态的路径无障碍、工作区无人、急停可触达。先移动到记录姿态；到位后开始等待管道")
            arm.enable(); enabled = True
            current = stage_to_recorded_state()
            print("[state] 已到达 CSV 最终 state；现在启动目标检测和运动预测。", flush=True)
        else:
            current = list(recorded_final)
            print("[dry-run] 不移动机械臂；假定当前已经位于 CSV 最终 state。", flush=True)

        print("[robot] IK seed joints:", np.round(current, 4).tolist(), flush=True)

        sys.path.insert(0, str(ROOT / "conveyor_grasp_bundle/scripts"))
        from conveyor_dn110 import fit_elbow, geometry
        capture_args = SimpleNamespace(camera_name=args.camera_name,
                                       camera_timeout=args.camera_timeout,
                                       camera_frame=args.camera_frame,
                                       support_z=None, belt_bounds=None)
        perception_started = time.monotonic()
        fast_observation = lambda: observe_component_center(
            args, planner, T_base_camera, capture_args)
        if args.perception == "rgbd-cad":
            # Capture once, gate on that frame, and fit CAD on the same points.
            # A second capture here could miss the moving pipe while fit_elbow
            # is running.
            rgbd_capture = lambda: capture_rgbd_observation(
                args, planner, T_base_camera, capture_args, verbose=False)
            fit_capture = lambda captured: fit_object_pose_from_capture(
                args, fit_elbow, T_base_camera, captured)
            observation = lambda: fit_capture(rgbd_capture())
            gated_observation = lambda: observe_full_object_pose_when_ready(
                args, rgbd_capture, fit_capture)
        elif args.perception == "rgbd-fast":
            rgbd_capture = lambda: capture_rgbd_observation(
                args, planner, T_base_camera, capture_args, verbose=False)
            # Use the cached U009 collision vertices for the support-height
            # calculation.  This is only a 70 ms one-time geometry load and
            # avoids putting the CAD bounds box at the belt while the real
            # elbow has a different lowest point after its resting roll.
            fast_model_vertices = geometry()[1]
            fast_pose_capture = lambda captured: fit_fast_object_pose_from_capture(
                args, T_base_camera, object_data, captured,
                model_vertices=fast_model_vertices)
            observation = lambda: fast_pose_capture(rgbd_capture())
            gated_observation = observation
        else:
            observation = lambda: observe_object_pose(
                args, planner, fit_elbow, T_base_camera, object_data, capture_args,
                geometry()[1])
            gated_observation = observation
        waited_observation = lambda: wait_for_object_observation(
            gated_observation, args.object_wait_timeout, args.object_retry_interval)
        print("[perception] 机械臂已就位，等待管道进入相机视野。", flush=True)
        # After a full CAD fit, sample the next RGB-D frame directly.  Do not
        # wait for an arbitrary later component, which could be a different
        # conveyor item and would corrupt the velocity estimate.
        second_observer = (fast_observation
                           if args.dynamic_scene
                           and args.perception in ("rgbd-cad", "rgbd-fast")
                           else None)
        observed_object_pose, motion_velocity, latest_observation, motion_dt = (
            estimate_two_frame_motion(args, waited_observation, second_observer))
        T_base_object, evidence, rgb, depth, K, fit = latest_observation
        motion_state = classify_conveyor_velocity(
            motion_velocity,
            min_motion_speed_m_s=float(getattr(args, "min_motion_speed_mm_s", 5.0)) / 1000.0,
            max_cross_axis_speed_m_s=float(
                getattr(args, "max_cross_axis_speed_mm_s", 8.0)) / 1000.0,
            conveyor_axis=getattr(args, "conveyor_axis", "y"),
            conveyor_direction=getattr(args, "conveyor_direction", 1),
        )
        dynamic_motion_active = bool(
            args.dynamic_scene and motion_state["state"] == "moving")
        dynamic_preview = dynamic_motion_active
        preview_required = bool(
            args.execute or args.show_palm_preview or rgbd_pose_preview
            or dynamic_preview)
        if dynamic_preview and not has_display:
            raise RuntimeError(
                "动态 RGB-D 拦截预览需要 DISPLAY/WAYLAND_DISPLAY；"
                "请在图形终端运行或显式使用 --static-scene")
        if dynamic_motion_active:
            # Generate palm targets at the estimated future contact pose. The
            # second frame is acquired only after the object has appeared.
            T_base_object = predict_object_pose(
                observed_object_pose, motion_velocity, args.motion_prediction_horizon)
            evidence["prediction_horizon_s"] = float(args.motion_prediction_horizon)
            evidence["predicted_object_pose_world"] = T_base_object.tolist()
            print("[motion]", json.dumps({
                "frame_interval_s": motion_dt,
                "velocity_world_m_s": motion_velocity.tolist(),
                "prediction_horizon_s": args.motion_prediction_horizon,
                "predicted_translation_m": T_base_object[:3, 3].tolist(),
            }, ensure_ascii=False), flush=True)
        else:
            evidence["dynamic_scene"] = False

        if args.perception == "foundationpose":
            T_base_object, selected_orientation, orientation_scores = choose_foundationpose_orientation(
                arm, Pose, T_base_object, library, object_data, args.side, args.tcp,
                current, limits, args.orientation_hypothesis, args.orientation_probe_limit)
            evidence["orientation_hypothesis"] = selected_orientation
            evidence["orientation_probe_scores"] = orientation_scores
        print("[timing] perception:", json.dumps({
            "seconds": round(time.monotonic() - perception_started, 3),
            "mode": args.perception,
            "dynamic_scene": dynamic_motion_active,
        }, ensure_ascii=False), flush=True)

        # IK starts only after the second frame.  The resulting target is
        # immediately converted into segmented joint motion and executed.
        #
        # RGB-D PCA gives an unoriented major axis. In a dynamic scene, a
        # wrong 180-degree representative can make every palm pose miss the
        # arm workspace even though the same rgbd-fast pipeline succeeds for
        # another static orientation. Probe both hypotheses with the requested
        # ten-candidate shortlist before widening to the full pool.
        print("[plan] starting time-aware IK search after motion estimate", flush=True)
        plan_attempts = [("configured", T_base_object, observed_object_pose)]
        fast_yaw_auto_enabled = (
            args.perception == "rgbd-fast" and dynamic_motion_active
            and args.fast_yaw_hypothesis in ("auto", "alternate")
        )
        if fast_yaw_auto_enabled:
            alternate_predicted = alternate_fast_yaw_pose(T_base_object, object_data)
            alternate_observed = alternate_fast_yaw_pose(observed_object_pose, object_data)
            plan_attempts = (
                [("alternate", alternate_predicted, alternate_observed)]
                if args.fast_yaw_hypothesis == "alternate"
                else [("configured", T_base_object, observed_object_pose),
                      ("alternate", alternate_predicted, alternate_observed)]
            )

        first_plan_error = None
        selected_hypothesis = "configured"
        planning_elapsed = 0.0

        def show_intercept_failure_preview(preview_pose, preview_observed):
            """Expose the interception geometry when IK rejects every pose."""
            if (not dynamic_motion_active or args.intercept_palm_xy is None
                    or not has_display):
                if dynamic_motion_active and args.intercept_palm_xy is not None:
                    print("[preview] IK 失败，但当前没有 DISPLAY/WAYLAND_DISPLAY；"
                          "跳过拦截位置图像预览。", flush=True)
                return
            observed_center = evidence.get("component_center_base_m")
            predicted_center = None
            if observed_center is not None:
                predicted_center = (np.asarray(observed_center, dtype=float)
                                    + motion_velocity * float(args.motion_prediction_horizon))
            # Project the palm corridor at the median height of the library
            # palm poses.  This is a better diagnostic plane than the CAD
            # object origin, whose image projection may sit at the pipe edge.
            palm_z = []
            try:
                for _, palm, _ in planner.library_poses(
                        preview_pose, library, object_data):
                    palm = np.asarray(palm, dtype=float)
                    if palm.shape == (4, 4) and np.isfinite(palm).all():
                        palm_z.append(float(palm[2, 3]))
            except Exception:
                palm_z = []
            intercept_z = float(np.median(palm_z)) if palm_z else None
            try:
                confirmed = planner.show_intercept_preview(
                    T_base_camera, preview_pose, preview_observed,
                    args.intercept_palm_xy,
                    evidence.get("component_bbox_xywh"),
                    args.camera_name, args.camera_frame, args.camera_timeout,
                    observed_center_base=observed_center,
                    predicted_center_base=predicted_center,
                    intercept_z_base_m=intercept_z,
                    require_enter=True,
                )
                if not confirmed:
                    print("[preview] 已关闭拦截位置预览。", flush=True)
            except Exception as preview_error:  # noqa: BLE001 - preserve IK error
                print(f"[preview] 拦截位置预览失败：{preview_error}", flush=True)

        for hypothesis_name, hypothesis_predicted, hypothesis_observed in plan_attempts:
            trial_args = args
            # In auto mode, do not spend 30 seconds widening the first yaw
            # branch before giving the other PCA branch a chance.
            if fast_yaw_auto_enabled and args.fast_yaw_hypothesis == "auto":
                trial_args = copy.copy(args)
                trial_args.candidate_fallback = False
            print(f"[plan] yaw hypothesis={hypothesis_name}; "
                  f"candidate fallback={bool(getattr(trial_args, 'candidate_fallback', True))}",
                  flush=True)
            attempt_started = time.monotonic()
            try:
                row, diagnostics, _, attempt_elapsed = plan_library_grasp(
                    trial_args, arm, Pose, current, limits, hypothesis_predicted,
                    library, object_data, motion_velocity=motion_velocity,
                    observed_object_pose=hypothesis_observed)
                planning_elapsed += attempt_elapsed
                selected_hypothesis = hypothesis_name
                T_base_object = hypothesis_predicted
                observed_object_pose = hypothesis_observed
                if args.perception == "rgbd-fast":
                    evidence["fast_yaw_hypothesis"] = hypothesis_name
                break
            except RuntimeError as exc:
                planning_elapsed += time.monotonic() - attempt_started
                if first_plan_error is None:
                    first_plan_error = exc
                print(f"[plan] yaw hypothesis={hypothesis_name} failed: {exc}", flush=True)
                row = diagnostics = None
        else:
            # Preserve the full-pool fallback after both fast yaw probes fail,
            # but try the alternate branch first. In the common failure mode
            # the configured branch has a large relaxed pool while the
            # alternate branch has a small strict XY pool, so this ordering is
            # both faster and more likely to recover a reachable pose.
            if (fast_yaw_auto_enabled and args.fast_yaw_hypothesis == "auto"
                    and args.candidate_fallback):
                fallback_error = first_plan_error
                for hypothesis_name, hypothesis_predicted, hypothesis_observed in reversed(plan_attempts):
                    print(f"[plan] yaw shortlist failed; widening {hypothesis_name} pool",
                          flush=True)
                    fallback_started = time.monotonic()
                    try:
                        row, diagnostics, _, fallback_elapsed = plan_library_grasp(
                            args, arm, Pose, current, limits, hypothesis_predicted,
                            library, object_data, motion_velocity=motion_velocity,
                            observed_object_pose=hypothesis_observed)
                        planning_elapsed += fallback_elapsed
                        selected_hypothesis = hypothesis_name
                        T_base_object = hypothesis_predicted
                        observed_object_pose = hypothesis_observed
                        evidence["fast_yaw_hypothesis"] = hypothesis_name
                        break
                    except RuntimeError as exc:
                        planning_elapsed += time.monotonic() - fallback_started
                        fallback_error = exc
                        print(f"[plan] widened yaw hypothesis={hypothesis_name} failed: {exc}",
                              flush=True)
                else:
                    show_intercept_failure_preview(
                        plan_attempts[-1][1], plan_attempts[-1][2])
                    raise fallback_error
            else:
                show_intercept_failure_preview(
                    plan_attempts[-1][1], plan_attempts[-1][2])
                raise first_plan_error

        print("[timing] perception-to-plan:", json.dumps({
            "seconds": round(time.monotonic() - perception_started, 3),
            "ik_seconds": round(planning_elapsed, 3),
            "fast_yaw_hypothesis": selected_hypothesis,
        }, ensure_ascii=False), flush=True)

        (_, c, T_pre, T_grasp, T_lift, pre_target, grasp_target, lift_target,
         q_pre, q_grasp, q_lift, deltas, contact_time_s,
         contact_deadline_monotonic) = row
        # The selected row may have been translated to the estimated physical
        # arrival time. Use that final object pose for distance and preview
        # overlays instead of the initial fixed-horizon pose.
        planned_object_pose = object_pose_from_library_palm(T_grasp, c)
        center_metrics = palm_object_center_metrics(planned_object_pose, T_grasp, object_data)
        center_metrics.update({
            "candidate": c["candidate_id"],
            "center_definition": "midpoint of CAD bounds_object_m",
            "palm_frame": library.get("frames", {}).get("palm_frame"),
            "interpretation": "3D palm-origin to CAD-bounds-center distance; not surface clearance",
        })
        print("[distance] palm ↔ object center:",
              json.dumps(center_metrics, ensure_ascii=False), flush=True)
        print(
            "[pose] RGB-D 预览将显示 grasp_pipe.py 最终选中的 library palm pose；"
            "IK 目标已用官方 A7+O6 安装变换换算到 SDK TCP frame。",
            flush=True,
        )
        if contact_deadline_monotonic is not None:
            remaining_contact = max(0.0, contact_deadline_monotonic - time.monotonic())
            print("[intercept] 预计接触："
                  f"{contact_time_s:.2f} s（当前规划完成后剩余约 "
                  f"{remaining_contact:.2f} s）；到预抓取位后等待管道到达。",
                  flush=True)
        # Preview the actual collision mesh extent.  Projecting the eight
        # corners of object.json's axis-aligned bounds creates a much larger
        # rectangle around the elbow because those corners are mostly empty
        # space. geometry() is cached, so this does not add repeated latency.
        _, object_vertices, _ = geometry()
        cad_bbox = planner.project_model_bbox(
            object_vertices, planned_object_pose, T_base_camera, K, rgb.shape)
        if preview_required:
            confirmed = planner.show_palm_pose(
                T_base_camera, T_grasp, c["candidate_id"],
                evidence.get("component_bbox_xywh"), cad_bbox,
                args.camera_name, args.camera_frame, args.camera_timeout,
                require_enter=True,
            )
            if not confirmed:
                raise RuntimeError(
                    "操作者取消抓取；未执行预抓取、抓取或手部动作；"
                    "机械臂可能已停在记录姿态"
                )
        else:
            print("[preview] interactive palm-pose window disabled; use --show-palm-preview "
                  "or an RGB-D perception mode to enable", flush=True)
        stage_specs = [
            ("current_to_pregrasp", current, q_pre),
            ("pregrasp_to_grasp", q_pre, q_grasp),
            ("grasp_to_lift", q_grasp, q_lift),
        ]
        stage_joint_delta = {}
        for stage_name, q_from, q_to in stage_specs:
            per_joint = [abs(float(b) - float(a)) for a, b in zip(q_from, q_to)]
            limiting_joint = int(np.argmax(per_joint))
            stage_joint_delta[stage_name] = {
                "max_rad": per_joint[limiting_joint],
                "max_deg": math.degrees(per_joint[limiting_joint]),
                "limiting_joint_1based": limiting_joint + 1,
                "per_joint_abs_rad": per_joint,
            }
        print("[plan] chosen:", json.dumps({"candidate":c["candidate_id"],
              "mode":c["grasp_mode"],"mouth":c["mouth_id"],
              "intercept_contact_time_s": (contact_time_s
                                             if contact_deadline_monotonic is not None
                                             else None),
              "palm_poses_zyx":{"pregrasp":planner.pose_matrix_to_zyx(T_pre),
                                "grasp":planner.pose_matrix_to_zyx(T_grasp),
                                "lift":planner.pose_matrix_to_zyx(T_lift)},
              "sdk_tcp_targets_zyx":{"pregrasp":[pre_target.x,pre_target.y,pre_target.z,pre_target.rx,pre_target.ry,pre_target.rz],
                                      "grasp":[grasp_target.x,grasp_target.y,grasp_target.z,grasp_target.rx,grasp_target.ry,grasp_target.rz],
                                      "lift":[lift_target.x,lift_target.y,lift_target.z,lift_target.rx,lift_target.ry,lift_target.rz]},
              "stage_joint_delta":stage_joint_delta,
              "per_stage_delta_limit_rad":args.max_joint_delta,
              "motion_step_limit_rad":args.max_joint_delta,
              "fit_rms_mm": (fit["surface_rms_m"] * 1000
                             if args.perception == "rgbd-cad" else None)},
              ensure_ascii=False), flush=True)
        stage_paths = {
            "current_to_pregrasp": split_joint_path(current, q_pre, args.max_joint_delta),
            "pregrasp_to_grasp": split_joint_path(q_pre, q_grasp, args.max_joint_delta),
            "grasp_to_lift": split_joint_path(q_grasp, q_lift, args.max_joint_delta),
        }
        segment_summary = {
            name: {"segments": len(path),
                   "step_limit_rad": args.max_joint_delta,
                   "total_max_joint_delta_rad": stage_joint_delta[name]["max_rad"]}
            for name, path in stage_paths.items()
        }
        print("[plan] 分段路点：" + json.dumps(segment_summary, ensure_ascii=False), flush=True)
        print("[SAFETY] IK 不含碰撞检测；运动路径和夹爪/环境间隙必须由现场人员监视。",flush=True)
        print(f"[hand] 到达 grasp 后自动闭合 O6，target={args.hand_close_percent}%, speed raw={args.hand_speed}", flush=True)
        if not args.execute:
            print("[dry-run] 未使能、未运动、未控制手。",flush=True)
            return 0
        print("[confirm] 已在 RGB palm pose 预览中按 Enter；开始前往预抓取位。", flush=True)

        def verify_endpoint(label, target, *, position_tolerance=None,
                            rotation_tolerance=None):
            position_tolerance = (args.position_tolerance
                                  if position_tolerance is None
                                  else position_tolerance)
            rotation_tolerance = (args.rotation_tolerance
                                  if rotation_tolerance is None
                                  else rotation_tolerance)
            grace_s = float(args.endpoint_error_grace_time)
            deadline = time.monotonic() + grace_s
            last_report = 0.0
            best = (float("inf"), float("inf"))
            while True:
                actual = arm.get_pose()
                pe, re = goto._pose_errors(target, actual)
                best = min(best, (pe, re), key=lambda pair: pair[0] + 0.02 * pair[1])
                print_now = (last_report == 0.0
                             or time.monotonic() - last_report >= 0.5
                             or pe <= position_tolerance and re <= rotation_tolerance)
                if print_now:
                    print(f"[move] {label} endpoint feedback error: "
                          f"{pe*1000:.1f} mm / {re:.3f} rad "
                          f"(limit {position_tolerance*1000:.1f} mm / "
                          f"{rotation_tolerance:.3f} rad)", flush=True)
                    last_report = time.monotonic()
                if pe <= position_tolerance and re <= rotation_tolerance:
                    if grace_s > 0.0 and time.monotonic() + 1e-9 < deadline:
                        print(f"[move] {label}: 反馈已回到阈值内，继续后续动作", flush=True)
                    return
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise RuntimeError(
                        f"{label}: 到位误差超限，停止后续动作；"
                        f"grace={grace_s:.1f}s，最佳={best[0]*1000:.1f} mm / "
                        f"{best[1]:.3f} rad")
                if last_report == 0.0 or time.monotonic() - last_report < 0.1:
                    print(f"[move] {label}: 误差暂时超限，保持使能等待反馈稳定 "
                          f"({remaining:.1f}s)", flush=True)
                time.sleep(min(0.1, remaining))

        def move_segmented(label, waypoints, final_target=None):
            print(f"[move] {label}: {len(waypoints)} 个关节分段", flush=True)
            for idx, q_waypoint in enumerate(waypoints, start=1):
                try:
                    arm.move_j(q_waypoint)
                except Exception:
                    try: arm.emergency_stop()
                    except Exception: pass
                    raise
                wait_until_settled(arm, args.settle_timeout)
                measured = list(arm.get_angles())
                err = max(abs(float(a)-float(b)) for a,b in zip(measured, q_waypoint))
                print(f"[move] {label} segment {idx}/{len(waypoints)} joint feedback max error: {err:.4f} rad", flush=True)
                if err > args.joint_tolerance:
                    raise RuntimeError(f"{label} 第 {idx} 段：关节到位误差超限，停止后续动作")
            if final_target is not None:
                verify_endpoint(label, final_target)

        def move_linear(label, target):
            """Move continuously in Cartesian space for approach/lift stages."""
            start_angles = list(arm.get_angles())
            start_pose = arm.get_pose()
            print(f"[move] {label}: Cartesian MoveL；"
                  f"v={args.approach_linear_velocity:.3f} m/s；"
                  f"a={args.approach_acceleration:.3f} m/s²；"
                  f"ω={args.approach_angular_velocity:.3f} rad/s",
                  flush=True)
            try:
                arm.move_l(
                    target,
                    max_velocity=args.approach_linear_velocity,
                    max_angular_velocity=args.approach_angular_velocity,
                    acceleration=args.approach_acceleration,
                    angular_acceleration=args.approach_angular_acceleration,
                    current_pose=start_pose,
                    current_angles=start_angles,
                )
            except Exception:
                try: arm.emergency_stop()
                except Exception: pass
                raise
            wait_until_settled(arm, args.settle_timeout)
            verify_endpoint(
                label,
                target,
                position_tolerance=args.approach_position_tolerance,
                rotation_tolerance=args.approach_rotation_tolerance,
            )

        def wait_for_intercept_approach():
            """Hold at pregrasp until the moving pipe reaches the approach time."""
            if contact_deadline_monotonic is None:
                return
            approach_seconds = estimate_cartesian_motion_seconds(
                T_pre, T_grasp, args.approach_linear_velocity,
                args.approach_angular_velocity)
            wait_s = interception_wait_seconds(
                contact_deadline_monotonic, approach_seconds,
                safety_margin=args.intercept_safety_margin)
            remaining = contact_deadline_monotonic - time.monotonic()
            if wait_s > 0.0:
                print("[intercept] 已到预抓取位；"
                      f"接近段预计 {approach_seconds:.2f} s，"
                      f"等待 {wait_s:.2f} s 后开始 pregrasp→grasp。", flush=True)
                deadline = time.monotonic() + wait_s
                while True:
                    left = deadline - time.monotonic()
                    if left <= 0.0:
                        break
                    time.sleep(min(0.05, left))
            elif remaining < -float(args.intercept_late_tolerance):
                print("[intercept] 已超过预计接触时刻 "
                      f"{-remaining:.2f} s；立即执行接近，结果可能错过管道。",
                      flush=True)
            else:
                print("[intercept] 已到预抓取位；无需额外等待，立即执行接近。",
                      flush=True)

        move_segmented("current→pregrasp", stage_paths["current_to_pregrasp"], pre_target)
        wait_for_intercept_approach()
        move_linear("pregrasp→grasp", grasp_target)
        # From this point on the hand may have contacted the pipe. Keep the arm
        # enabled even if closure feedback or the operator check fails.
        holding_object = True
        reached_target = close_o6(hand, args.hand_close_percent, args.hand_speed, args.hand_timeout)
        if reached_target:
            ask("闭合目标已到位。请确认管道确实被夹住、手指与传送带无干涉后，再确认抬升")
        else:
            ask("手指反馈在目标前停止；这不证明触发了保护或已抓稳。请检查物体夹持/间隙，确认可以安全抬升后再继续；否则 Ctrl-C")
        move_linear("grasp→vertical lift", lift_target)
        print("[done] 已抬升到目标高度并停在该位姿；机械臂保持使能以支撑负载。脚本不会自动继续或失能，请现场监护。",flush=True)
        while True:
            try:
                command = input("[hold] 机械臂继续保持当前位姿；仅在负载已被外部可靠支撑/取下后输入 release：").strip().lower()
            except EOFError as exc:
                raise RuntimeError("保持负载时需要保持交互终端运行；未收到 release，机器人仍保持使能") from exc
            if command == "release":
                ask("再次确认负载已由外部可靠支撑/取下；确认后将使能关闭")
                holding_object = False
                return 0
            print("[hold] 未收到 release；继续保持当前位姿，不执行后续动作。", flush=True)
    except KeyboardInterrupt:
        if enabled and not locals().get("holding_object", False):
            try: arm.emergency_stop()
            except Exception: pass
        elif enabled:
            print("[SAFETY] 可能仍夹持/承载物体；未自动急停或失能，请立即现场接管。", flush=True)
        raise
    except Exception:
        if enabled and not locals().get("holding_object", False):
            try: arm.emergency_stop()
            except Exception: pass
        elif enabled:
            print("[SAFETY] 可能仍夹持/承载物体；未自动急停或失能，请立即现场接管。", flush=True)
        raise
    finally:
        # On Ctrl-C, terminal close (SIGHUP), or SIGTERM, recover to zero before
        # disabling only when no object may be held.  A hard kill (SIGKILL), power
        # loss, or process crash cannot be caught by Python.
        if abort_state["requested"] and args.abort_home:
            recover_abort_home(
                arm, args, enabled=enabled,
                holding_object=locals().get("holding_object", False))
        # Never automatically disable the arm while it may be carrying the pipe.
        if enabled and not locals().get("holding_object", False):
            try: arm.disable()
            except Exception: pass
        if not locals().get("holding_object", False):
            try: arm.close()
            except Exception: pass
            if hand is not None:
                try: hand.close()
                except Exception: pass
        else:
            print("[SAFETY] 当前可能仍持有负载：未自动失能/关闭控制通道；请现场接管。", flush=True)
        for signum, handler in previous_handlers.items():
            try:
                signal.signal(signum, handler)
            except Exception:
                pass


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    foundationpose_grasp.add_arguments(p)
    grasp_camera.add_arguments(p)
    p.add_argument("--execute",action="store_true",help="允许真机执行；默认 dry-run")
    p.add_argument("--abort-home", action="store_true",
                   help="Ctrl-C/SIGHUP/SIGTERM 时，在未持有管件的前提下低速回到零关节位")
    p.add_argument("--abort-home-joints", nargs=7, type=float,
                   default=[0.0] * 7, metavar=("J1", "J2", "J3", "J4", "J5", "J6", "J7"),
                   help="abort-home 目标关节角（rad），默认全零")
    p.add_argument("--abort-home-step", type=float, default=0.08,
                   help="abort-home 相邻关节路点最大步长（rad）")
    p.add_argument("--abort-home-velocity", type=float, default=0.03,
                   help="abort-home 低速速度（rad/s）")
    p.add_argument("--abort-home-acceleration", type=float, default=1.0,
                   help="abort-home 加速度（rad/s²）")
    p.add_argument("--abort-home-settle-timeout", type=float, default=2.0,
                   help="abort-home 每段等待稳定的超时（s）")
    p.add_argument("--camera-name",default="gemini")
    p.add_argument("--camera-frame",default="gemini_color_optical_frame")
    p.add_argument("--camera-timeout",type=float,default=10.)
    p.add_argument("--show-palm-preview", action="store_true",
                   help="dry-run 时也显示交互式 palm pose 预览；--execute 会自动开启")
    p.add_argument("--belt-roi", nargs=4, type=int, metavar=("X_MIN", "Y_MIN", "X_MAX", "Y_MAX"),
                   help="Belt ROI in RGB pixels, upper bounds excluded "
                        f"(640x480 default: {DEFAULT_BELT_ROI_PX})")
    p.add_argument("--start-state-csv",type=Path,default=None,
                   help="手动拖拽记录 CSV；默认使用 Log/ 中最新 left_arm_drag_state_*.csv")
    p.add_argument("--simplify-tolerance",type=float,default=.015,
                   help="CSV 回放轨迹简化容差，与 replay_drag_state.py 一致 (rad)")
    p.add_argument("--max-start-delta",type=float,default=.6,
                   help="当前姿态接入 CSV 最近采样点的最大关节差，与 replay_drag_state.py 一致 (rad)")
    p.add_argument("--calibration",type=Path,default=planner.DEFAULT_CALIBRATION)
    p.add_argument("--library",type=Path,default=planner.DEFAULT_LIBRARY)
    p.add_argument("--object",type=Path,default=planner.DEFAULT_OBJECT)
    p.add_argument("--can",default="can1")
    p.add_argument("--side",choices=("left","right"),default="left")
    p.add_argument("--hand-can",default="can2",help="O6 CAN 接口；已检测到左手 O6 在 can2")
    p.add_argument("--hand-close-percent",nargs=6,type=float,
                   default=[40.,7.,0.,0.,0.,0.],
                   metavar=("THUMB_FLEX","THUMB_ABD","INDEX","MIDDLE","RING","PINKY"),
                   help="O6 calibrated target percentages (default is official fist preset conversion)")
    p.add_argument("--hand-speed",type=int,default=100,
                   help="O6 raw speed count, explicitly configured before closing")
    p.add_argument("--hand-timeout",type=float,default=60.,
                   help="seconds to wait for O6 target feedback; timeout blocks lift")
    p.add_argument("--tcp",nargs=3,type=float,default=[0.,0.,0.],
                   metavar=("DX", "DY", "DZ"),
                   help="额外 SDK TCP 平移（米），相对 A7 最后一个 URDF link；默认零。library palm 安装变换会自动补偿")
    p.add_argument("--candidate-limit",type=int,default=10,
                   help="动态场景首轮 IK 候选数；默认 10，0 表示直接搜索整个库")
    p.add_argument("--candidate-selection", choices=("diverse", "ranked"), default="diverse",
                   help="候选筛选：diverse 分组姿态采样（默认）或 ranked 旧排序前缀")
    p.add_argument("--no-candidate-fallback", dest="candidate_fallback", action="store_false", default=True,
                   help="首轮候选失败时不自动扩大到完整库；默认会自动扩大搜索")
    p.add_argument("--ik-shortlist-size",type=int,default=8,
                   help="完成 pregrasp 粗筛后继续计算 grasp/lift IK 的候选数量（默认 8）")
    p.add_argument("--ik-early-stop", dest="ik_early_stop", action="store_true", default=True,
                   help="按 library 优先级找到第一个完整 IK 候选后立即执行（默认开启）")
    p.add_argument("--ik-search-all", dest="ik_early_stop", action="store_false",
                   help="关闭 IK 快速路径，先筛选完整 shortlist 后再按分数选择")
    p.add_argument("--dynamic-scene", dest="dynamic_scene", action="store_true", default=True,
                   help="使用两帧 RGB-D 估计物体速度并预测抓取时刻位姿（默认开启）")
    p.add_argument("--static-scene", dest="dynamic_scene", action="store_false",
                   help="只使用单帧 RGB-D 位姿，不进行运动预测")
    p.add_argument("--measure-conveyor-speed", action="store_true",
                   help="只用 RGB-D/CAD 测量传送带速度；不连接 A7/O6、不做 IK、不运动")
    p.add_argument("--speed-monitor", action="store_true",
                   help="测速后继续等待并测量后续管件；按 Ctrl-C 停止")
    p.add_argument("--motion-observation-interval", type=float, default=.15,
                   help="两帧 RGB-D 观测的目标时间间隔（秒）")
    p.add_argument("--max-motion-interval", type=float, default=2.0,
                   help="动态测速允许的两帧最大 RGB-D 时间间隔（秒）")
    p.add_argument("--min-motion-speed-mm-s", type=float, default=5.0,
                   help="低于该速度视为传送带停止，动态规划自动退化为静态目标（mm/s）")
    p.add_argument("--conveyor-axis", choices=("x", "y"), default="y",
                   help="传送带在 A7 base 中的运动轴；现场已验证默认是 y")
    p.add_argument("--conveyor-direction", choices=(-1, 1), type=int, default=1,
                   help="传送带沿该轴的方向，+1 或 -1；现场已验证默认是 +1")
    p.add_argument("--max-cross-axis-speed-mm-s", type=float, default=8.0,
                   help="允许的 RGB-D 横向/竖向速度噪声上限（mm/s）")
    p.add_argument("--motion-prediction-horizon", type=float, default=1.20,
                   help="从第二帧观测到预计 palm 接触时刻的预测时间（秒）")
    p.add_argument("--intercept-palm-x", type=float, default=None,
                   help="拦截模式：base x 运动时让候选 palm 在 X 进入拦截区；"
                        "base y 运动请改用 --intercept-palm-xy")
    p.add_argument("--intercept-palm-xy", nargs=4, type=float, default=None,
                   metavar=("X_MIN", "X_MAX", "Y_MIN", "Y_MAX"),
                   help="拦截模式：动态时使用 palm XY 进入区域；静态 t=0 时仅作参考；与 --intercept-palm-x 互斥")
    p.add_argument("--intercept-max-time", type=float, default=6.0,
                   help="候选允许等待管道进入拦截区的最长时间（秒）")
    p.add_argument("--intercept-safety-margin", type=float, default=.10,
                   help="动态拦截在接近前保留的时间余量（秒）")
    p.add_argument("--intercept-late-tolerance", type=float, default=.50,
                   help="超过预计接触时刻后仍允许立即接近的宽限时间（秒）")
    p.add_argument("--max-object-speed", type=float, default=.50,
                   help="允许的最大视觉估计物体速度（m/s）")
    p.add_argument("--object-wait-timeout", type=float, default=20.0,
                   help="机械臂到记录姿态后等待管道进入相机视野的最长时间（秒）")
    p.add_argument("--object-retry-interval", type=float, default=.10,
                   help="目标暂时不可见时重新采集 RGB-D 的间隔（秒）")
    p.add_argument("--object-edge-margin",type=float,default=12.0,
                   help="CAD fit 前要求管道 bbox 离 belt ROI 边缘的最小像素距离")
    p.add_argument("--pregrasp-distance",type=float,default=.08)
    p.add_argument("--lift-height",type=float,default=.04,
                   help="抓取后沿 base Z 抬升高度 (m，默认 0.04；dry-run 请先确认 IK)")
    p.add_argument("--max-fit-rms-mm",type=float,default=3.5)
    p.add_argument("--fast-resting-roll-deg", type=float, default=22.0,
                   help="rgbd-fast 的 U009 已知静态放置 roll（默认 22°）")
    p.add_argument("--fast-yaw-offset-deg", type=float, default=180.0,
                   help="rgbd-fast PCA 主轴到 U009 object X 轴的 yaw 修正（度；当前 U009 坐标系为 180°）")
    p.add_argument("--fast-yaw-hypothesis", choices=("auto", "configured", "alternate"),
                   default="auto",
                   help="rgbd-fast 的 PCA 180°方向：auto 动态首轮失败时自动尝试另一分支")
    p.add_argument("--fast-support-clearance-mm", type=float, default=1.0,
                   help="rgbd-fast 将模型最低点放在传送带平面上方的余量（毫米）")
    p.add_argument("--fast-min-pca-ratio", type=float, default=1.15,
                   help="rgbd-fast 轮廓主方向最小 PCA 特征值比")
    p.add_argument("--max-joint-delta",type=float,default=.20)
    p.add_argument("--velocity",type=float,default=.08,
                   help="current→pregrasp 关节速度上限（rad/s）")
    p.add_argument("--acceleration",type=float,default=1.,
                   help="current→pregrasp 关节加速度上限（rad/s²）")
    p.add_argument("--approach-linear-velocity", type=float, default=.05,
                   help="pregrasp→grasp 与 grasp→lift 的 Cartesian 线速度（m/s）")
    p.add_argument("--approach-angular-velocity", type=float, default=.30,
                   help="pregrasp→grasp 与 grasp→lift 的角速度（rad/s）")
    p.add_argument("--approach-acceleration", type=float, default=.15,
                   help="Cartesian 线加速度（m/s²）")
    p.add_argument("--approach-angular-acceleration", type=float, default=.20,
                   help="Cartesian 角加速度（rad/s²）")
    p.add_argument("--approach-position-tolerance", type=float, default=.006,
                   help="Cartesian 接近/抬升阶段位置误差阈值（m，默认 6 mm）")
    p.add_argument("--approach-rotation-tolerance", type=float, default=.05,
                   help="Cartesian 接近/抬升阶段姿态误差阈值（rad）")
    p.add_argument("--settle-timeout",type=float,default=4.)
    p.add_argument("--endpoint-error-grace-time", type=float, default=2.0,
                   help="末端误差超限后保持使能并等待反馈回稳的时间（秒；0 表示立即停止）")
    p.add_argument("--position-tolerance",type=float,default=.006,
                   help="current→pregrasp 末端位置误差阈值（m，默认 6 mm）")
    p.add_argument("--rotation-tolerance",type=float,default=.04)
    p.add_argument("--joint-tolerance",type=float,default=.04,help="每个关节分段到位误差上限 (rad)")
    args = p.parse_args(argv)
    if args.belt_roi is not None:
        left, top, right, bottom = args.belt_roi
        if not (0 <= left < right and 0 <= top < bottom):
            p.error("--belt-roi requires 0 <= X_MIN < X_MAX and 0 <= Y_MIN < Y_MAX")
    # Match replay_drag_state's conservative operating envelope and reject bad
    # motion parameters before connecting to RGB-D/robot or starting IK work.
    if not 0.0 < args.velocity <= 0.3:
        p.error("--velocity 必须在 (0, 0.3] rad/s 内")
    if not 1.0 <= args.acceleration <= 2.0:
        p.error("--acceleration 必须在 [1, 2] rad/s² 内（A7 SDK 最小值为 1.0）")
    if not 0.0 < args.approach_linear_velocity <= 0.4:
        p.error("--approach-linear-velocity 必须在 (0, 0.4] m/s 内")
    if not 0.0 < args.approach_angular_velocity <= 3.0:
        p.error("--approach-angular-velocity 必须在 (0, 3] rad/s 内")
    if not 0.0 < args.approach_acceleration <= 1.0:
        p.error("--approach-acceleration 必须在 (0, 1] m/s² 内")
    if not 0.0 < args.approach_angular_acceleration <= 1.0:
        p.error("--approach-angular-acceleration 必须在 (0, 1] rad/s² 内")
    if not 0.0 < args.approach_position_tolerance <= 0.02:
        p.error("--approach-position-tolerance 必须在 (0, 0.02] m 内")
    if not 0.0 < args.approach_rotation_tolerance <= 0.3:
        p.error("--approach-rotation-tolerance 必须在 (0, 0.3] rad 内")
    if args.endpoint_error_grace_time < 0.0:
        p.error("--endpoint-error-grace-time 必须为非负数")
    if not 0.0 < args.max_joint_delta <= 0.2:
        p.error("--max-joint-delta 必须在 (0, 0.2] rad 内")
    if not 0.0 <= args.simplify_tolerance <= 0.05:
        p.error("--simplify-tolerance 必须在 [0, 0.05] rad 内")
    if not 0.0 < args.max_start_delta <= 0.8:
        p.error("--max-start-delta 必须在 (0, 0.8] rad 内")
    if args.candidate_limit < 0:
        p.error("--candidate-limit 必须为非负整数")
    if args.ik_shortlist_size <= 0:
        p.error("--ik-shortlist-size 必须为正整数")
    if args.motion_observation_interval <= 0:
        p.error("--motion-observation-interval 必须为正数")
    if args.max_motion_interval <= 0:
        p.error("--max-motion-interval 必须为正数")
    if args.min_motion_speed_mm_s < 0:
        p.error("--min-motion-speed-mm-s 必须为非负数")
    if args.max_cross_axis_speed_mm_s < 0:
        p.error("--max-cross-axis-speed-mm-s 必须为非负数")
    if args.motion_prediction_horizon < 0:
        p.error("--motion-prediction-horizon 必须为非负数")
    if args.intercept_palm_x is not None and not math.isfinite(args.intercept_palm_x):
        p.error("--intercept-palm-x 必须为有限数")
    if args.intercept_palm_x is not None and args.intercept_palm_xy is not None:
        p.error("--intercept-palm-x 与 --intercept-palm-xy 只能选一个")
    if args.intercept_palm_xy is not None:
        x_min, x_max, y_min, y_max = args.intercept_palm_xy
        if not all(math.isfinite(value) for value in args.intercept_palm_xy):
            p.error("--intercept-palm-xy 必须为有限数")
        if not x_min < x_max or not y_min < y_max:
            p.error("--intercept-palm-xy 需要满足 X_MIN<X_MAX 且 Y_MIN<Y_MAX")
    if args.intercept_max_time <= 0:
        p.error("--intercept-max-time 必须为正数")
    if args.intercept_safety_margin < 0.0:
        p.error("--intercept-safety-margin 必须为非负数")
    if args.intercept_late_tolerance < 0.0:
        p.error("--intercept-late-tolerance 必须为非负数")
    if (args.intercept_palm_x is not None or args.intercept_palm_xy is not None) and not args.dynamic_scene:
        p.error("--intercept-palm-x 需要动态场景；请去掉 --static-scene")
    if args.measure_conveyor_speed and args.perception not in ("rgbd-cad", "rgbd-fast"):
        p.error("--measure-conveyor-speed 必须配合 --perception rgbd-cad 或 rgbd-fast")
    if args.speed_monitor and not args.measure_conveyor_speed:
        p.error("--speed-monitor 必须配合 --measure-conveyor-speed")
    if args.measure_conveyor_speed and not args.dynamic_scene:
        p.error("--measure-conveyor-speed 需要动态场景的两帧观测；请去掉 --static-scene")
    if args.max_object_speed <= 0:
        p.error("--max-object-speed 必须为正数")
    if args.object_wait_timeout <= 0:
        p.error("--object-wait-timeout 必须为正数")
    if args.object_retry_interval <= 0:
        p.error("--object-retry-interval 必须为正数")
    if args.object_edge_margin < 0:
        p.error("--object-edge-margin 必须为非负数")
    for name in ("fast_resting_roll_deg", "fast_yaw_offset_deg",
                 "fast_support_clearance_mm", "fast_min_pca_ratio"):
        if not math.isfinite(float(getattr(args, name))):
            p.error(f"--{name.replace('_', '-')} 必须为有限数")
    if args.fast_support_clearance_mm < 0:
        p.error("--fast-support-clearance-mm 必须为非负数")
    if args.fast_min_pca_ratio < 1.0:
        p.error("--fast-min-pca-ratio 必须至少为 1.0")
    if not 0.0 < args.abort_home_step <= 0.2:
        p.error("--abort-home-step 必须在 (0, 0.2] rad 内")
    if not 0.0 < args.abort_home_velocity <= 0.1:
        p.error("--abort-home-velocity 必须在 (0, 0.1] rad/s 内")
    if not 1.0 <= args.abort_home_acceleration <= 2.0:
        p.error("--abort-home-acceleration 必须在 [1, 2] rad/s² 内")
    if not 0.0 < args.abort_home_settle_timeout:
        p.error("--abort-home-settle-timeout 必须为正")
    if len(args.abort_home_joints) != 7 or not all(math.isfinite(x) for x in args.abort_home_joints):
        p.error("--abort-home-joints 必须包含 7 个有限关节角")
    return args


if __name__=="__main__":
    try:
        if not any(option in sys.argv[1:] for option in ("-h", "--help")):
            grasp_camera.prepare_environment()
        raise SystemExit(run(parse_args()))
    except KeyboardInterrupt: raise SystemExit("中断：已尝试软件急停")
    except Exception as exc:
        print(f"[grasp] ERROR: {exc}",file=sys.stderr,flush=True)
        raise SystemExit(1)
