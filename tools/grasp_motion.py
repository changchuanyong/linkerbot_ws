"""Conveyor motion estimation, prediction and interception timing."""

import json
import math
import time

import numpy as np


def estimate_joint_motion_seconds(q_from, q_to, velocity, *, floor=0.0):
    """Estimate simultaneous joint motion time for the dry-run intersection check."""
    velocity = float(velocity)
    if velocity <= 0.0 or not math.isfinite(velocity):
        return float("inf")
    delta = np.asarray(q_to, dtype=float) - np.asarray(q_from, dtype=float)
    if delta.shape != (7,) or not np.isfinite(delta).all():
        return float("inf")
    return max(float(floor), float(np.max(np.abs(delta))) / velocity)


def estimate_cartesian_motion_seconds(T_from, T_to, linear_velocity, angular_velocity, *, floor=0.0):
    """Estimate a MoveL duration from translation and rotation distance.

    The SDK performs the actual interpolation, so this is deliberately a
    conservative scheduling estimate used only to decide when to leave the
    pregrasp wait pose.  Translation and rotation are simultaneous; the
    slower component determines the duration.
    """
    linear_velocity = float(linear_velocity)
    angular_velocity = float(angular_velocity)
    if (
        linear_velocity <= 0.0
        or angular_velocity <= 0.0
        or not math.isfinite(linear_velocity)
        or not math.isfinite(angular_velocity)
    ):
        return float("inf")
    first = np.asarray(T_from, dtype=float)
    second = np.asarray(T_to, dtype=float)
    if (
        first.shape != (4, 4)
        or second.shape != (4, 4)
        or not np.isfinite(first).all()
        or not np.isfinite(second).all()
    ):
        return float("inf")
    translation_m = float(np.linalg.norm(second[:3, 3] - first[:3, 3]))
    relative = first[:3, :3].T @ second[:3, :3]
    cosine = float(np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0))
    rotation_rad = float(math.acos(cosine))
    return max(float(floor), translation_m / linear_velocity, rotation_rad / angular_velocity)


def interception_wait_seconds(contact_deadline, approach_seconds, now=None, safety_margin=0.10):
    """Return how long to hold at pregrasp before starting the approach."""
    if contact_deadline is None:
        return 0.0
    now = time.monotonic() if now is None else float(now)
    approach_seconds = float(approach_seconds)
    safety_margin = max(0.0, float(safety_margin))
    if not math.isfinite(approach_seconds):
        return 0.0
    return max(0.0, float(contact_deadline) - now - approach_seconds - safety_margin)


def predict_object_pose(T_base_object, velocity_world, horizon_s):
    """Predict translation while preserving the latest observed orientation."""
    predicted = np.asarray(T_base_object, dtype=float).copy()
    predicted[:3, 3] += np.asarray(velocity_world, dtype=float) * float(horizon_s)
    return predicted


def classify_conveyor_velocity(
    velocity,
    min_motion_speed_m_s=0.005,
    max_cross_axis_speed_m_s=0.008,
    conveyor_axis="y",
    conveyor_direction=1,
):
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
            f"measured [{vx * 1000:.2f}, {vy * 1000:.2f}, "
            f"{vz * 1000:.2f}] mm/s；拒绝这次两帧测量"
        )
    lateral_limit = max(max_cross_axis_speed_m_s, 0.35 * abs(axis_velocity))
    if cross_axis_speed > lateral_limit:
        raise RuntimeError(
            "RGB-D 速度方向与传送带不一致："
            f"expected base {'-' if conveyor_direction < 0 else '+'}{conveyor_axis}, "
            f"measured [{vx * 1000:.2f}, {vy * 1000:.2f}, "
            f"{vz * 1000:.2f}] mm/s；拒绝这次两帧测量"
        )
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
        dominant_axis = "x" if abs(horizontal_velocity[0]) >= abs(horizontal_velocity[1]) else "y"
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


def classify_belt_motion(args, velocity):
    """Convert the CLI thresholds from mm/s for all conveyor consumers."""
    return classify_conveyor_velocity(
        velocity,
        min_motion_speed_m_s=float(getattr(args, "min_motion_speed_mm_s", 5.0)) / 1000.0,
        max_cross_axis_speed_m_s=float(getattr(args, "max_cross_axis_speed_mm_s", 8.0)) / 1000.0,
        conveyor_axis=getattr(args, "conveyor_axis", "y"),
        conveyor_direction=getattr(args, "conveyor_direction", 1),
    )


def frame_interval(first, second, first_wall, second_wall):
    """Prefer sensor time only when both frames have a valid timestamp."""
    start = observation_stamp_seconds(first)
    end = observation_stamp_seconds(second)
    if start is not None and end is not None:
        return end - start, "rgbd_stamp_ns"
    return second_wall - first_wall, "wall_clock_fallback"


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
    dt, timing_source = frame_interval(first, second, first_wall_time, second_wall_time)
    if dt <= 1e-4:
        raise RuntimeError("两帧 RGB-D 时间间隔过小，无法估计物体速度")
    max_interval = float(getattr(args, "max_motion_interval", 2.0))
    if math.isfinite(max_interval) and dt > max_interval:
        raise RuntimeError(
            f"两帧 RGB-D 间隔过长：{dt:.3f} s > {max_interval:.3f} s；"
            "当前管道可能已离开视野，拒绝用不同管件计算速度"
        )

    first_motion_pose = motion_reference_pose(first)
    second_motion_pose = motion_reference_pose(second)
    motion = conveyor_motion_metrics(first_motion_pose, second_motion_pose, dt)
    velocity = np.asarray(motion["velocity_world_m_s"], dtype=float)
    speed = float(motion["speed_3d_m_s"])
    if not np.all(np.isfinite(velocity)) or speed > args.max_object_speed:
        raise RuntimeError(f"RGB-D 推算物体速度异常：{speed:.3f} m/s；请检查两帧配准和相机视野")
    classify_belt_motion(args, velocity)

    # Shift the fitted first-frame object pose by the component displacement.
    # This keeps CAD orientation/origin semantics while aligning the target to
    # the second RGB-D observation used for the velocity estimate.
    observed_pose = np.asarray(first[0], dtype=float).copy()
    observed_pose[:3, 3] += second_motion_pose[:3, 3] - first_motion_pose[:3, 3]
    evidence = dict(second[1])
    evidence.update(
        {
            "dynamic_scene": True,
            "motion_timing_source": timing_source,
            "estimated_velocity_world_m_s": velocity.tolist(),
            "estimated_speed_m_s": speed,
            "first_object_pose_world": np.asarray(first[0]).tolist(),
            "second_object_pose_world": np.asarray(second[0]).tolist(),
            "first_motion_reference_world": np.asarray(first_motion_pose).tolist(),
            "second_motion_reference_world": np.asarray(second_motion_pose).tolist(),
            "motion_measurement_method": second[1].get(
                "speed_measurement_method", "rgbd_component_median"
            ),
        }
    )
    evidence.update(motion)
    print(
        "[conveyor] "
        + json.dumps(
            {
                "timing_source": timing_source,
                "frame_interval_s": motion["motion_frame_interval_s"],
                "displacement_m": motion["displacement_base_m"],
                "velocity_base_m_s": motion["velocity_world_m_s"],
                "speed_xy_m_s": motion["conveyor_speed_xy_m_s"],
                "speed_xy_mm_s": motion["conveyor_speed_xy_mm_s"],
                "speed_3d_m_s": motion["speed_3d_m_s"],
                "dominant_belt_axis": motion["dominant_belt_axis"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    # Use the second RGB-D image for the preview, but retain the first CAD fit
    # as the fit evidence because the second frame intentionally skipped CAD
    # fitting.
    latest_fit = first[5] if first[5] is not None else second[5]
    latest = (observed_pose, evidence, second[2], second[3], second[4], latest_fit)
    return observed_pose, velocity, latest, dt
