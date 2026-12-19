"""RGB-D observations, belt ROI and pose fitting for the A7 grasp pipeline."""

import json
import math
import time

import numpy as np

import foundationpose_grasp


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


def capture_rgbd_observation(args, planner, T_base_camera, capture_args, *, verbose=False):
    """Capture one RGB-D frame and segmentation result for reuse by later stages."""
    configured_size = (args.width, args.height)
    belt_roi = args.belt_roi or default_belt_roi(configured_size)
    expected_size = configured_size if args.belt_roi is None else None
    return planner.get_rgbd_observation(
        capture_args,
        T_base_camera,
        belt_roi_px=belt_roi,
        expected_image_size=expected_size,
        show_preview=False,
        verbose=verbose,
    )


def fit_object_pose_from_capture(args, fit_elbow, T_base_camera, captured):
    """Fit CAD pose from an already captured RGB-D frame."""
    points, evidence, rgb, depth, K = captured
    t_obj, R_obj, fit = fit_elbow(points, None, max_surface_rms=args.max_fit_rms_mm / 1000.0)
    if fit["surface_rms_m"] > args.max_fit_rms_mm / 1000.0:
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
    print(
        "[fit]",
        json.dumps(
            {
                "rms_mm": fit["surface_rms_m"] * 1000,
                "depth_points": fit.get("pixels"),
                "bbox": evidence.get("component_bbox_xywh"),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return T_base_object, evidence, rgb, depth, K, fit


def _yaw_rotation(yaw):
    """Return a base-frame rotation about the calibrated vertical axis."""
    c, s = math.cos(float(yaw)), math.sin(float(yaw))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _x_rotation(angle):
    """Return a fixed U009 resting roll about the object-local X axis."""
    c, s = math.cos(float(angle)), math.sin(float(angle))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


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


def estimate_fast_object_pose(
    points_base,
    evidence,
    object_data,
    T_base_camera,
    *,
    model_vertices=None,
    resting_roll_deg=22.0,
    yaw_offset_deg=0.0,
    support_clearance_m=0.001,
    min_pca_ratio=1.15,
):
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
            f"RGB-D 管道轮廓方向不稳定：PCA ratio={pca_ratio:.3f} < {float(min_pca_ratio):.3f}"
        )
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
        corners = np.array(
            [[x, y, z] for x in bounds[:, 0] for y in bounds[:, 1] for z in bounds[:, 2]], dtype=float
        )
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
            plane_point_base = (
                np.asarray(T_base_camera, dtype=float)[:3, :3] @ plane_point_camera
                + np.asarray(T_base_camera, dtype=float)[:3, 3]
            )
    if (
        plane_point_base is None
        or plane_point_base.shape != (3,)
        or not np.isfinite(plane_point_base).all()
    ):
        # Older evidence did not expose a plane point.  This fallback remains
        # usable, but the returned pose is marked lower confidence below.
        translation[2] = float(np.median(points[:, 2])) - float(np.median(world_model[:, 2]))
        support_source = "component_median_fallback"
    else:
        translation[2] = (
            float(plane_point_base[2]) - float(world_model[:, 2].min()) + float(support_clearance_m)
        )
        support_source = "fitted_belt_plane"

    T_base_object = np.eye(4)
    T_base_object[:3, :3] = rotation
    T_base_object[:3, 3] = translation
    evidence = dict(evidence)
    evidence.update(
        {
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
        }
    )
    return T_base_object, evidence


def fit_fast_object_pose_from_capture(args, T_base_camera, object_data, captured, model_vertices=None):
    """Build a constrained U009 pose from one cached RGB-D capture."""
    points, evidence, rgb, depth, K = captured
    T_base_object, evidence = estimate_fast_object_pose(
        points,
        evidence,
        object_data,
        T_base_camera,
        model_vertices=model_vertices,
        resting_roll_deg=args.fast_resting_roll_deg,
        yaw_offset_deg=args.fast_yaw_offset_deg,
        support_clearance_m=args.fast_support_clearance_mm / 1000.0,
        min_pca_ratio=args.fast_min_pca_ratio,
    )
    print(
        "[fast-pose] "
        + json.dumps(
            {
                "yaw_deg": evidence["fast_pose_yaw_deg"],
                "yaw_offset_deg": evidence["fast_pose_yaw_offset_deg"],
                "pca_ratio": evidence["fast_pose_pca_ratio"],
                "support": evidence["fast_pose_support_source"],
                "object_center_base_m": evidence["fast_pose_object_center_base_m"],
                "component_center_base_m": evidence["component_center_base_m"],
                "bbox": evidence.get("component_bbox_xywh"),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return T_base_object, evidence, rgb, depth, K, None


def observe_object_pose(
    args, planner, fit_elbow, T_base_camera, object_data, capture_args, model_vertices=None
):
    """Capture one RGB-D object pose without changing any configured paths."""
    configured_size = (args.width, args.height)
    belt_roi = args.belt_roi or default_belt_roi(configured_size)
    expected_size = configured_size if args.belt_roi is None else None
    if args.perception == "foundationpose":
        T_base_object, evidence, rgb, depth, K = foundationpose_grasp.estimate(
            args,
            T_base_camera,
            object_data,
            belt_roi_px=belt_roi,
            expected_image_size=expected_size,
        )
        return T_base_object, evidence, rgb, depth, K, None
    captured = capture_rgbd_observation(args, planner, T_base_camera, capture_args, verbose=True)
    if args.perception == "rgbd-fast":
        return fit_fast_object_pose_from_capture(
            args, T_base_camera, object_data, captured, model_vertices
        )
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
    return (
        x >= left + margin and y >= top + margin and x + w <= right - margin and y + h <= bottom - margin
    )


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
    captured = capture_rgbd_observation(args, planner, T_base_camera, capture_args, verbose=False)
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
                print(
                    f"[perception] object visible after {attempts} attempt(s); "
                    f"waited {time.monotonic() - started:.2f} s",
                    flush=True,
                )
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
                    f"等待管道进入相机视野超时（{timeout_s:.1f} s）；最后一次感知错误：{exc}"
                ) from exc
            if attempts == 1 or attempts % 10 == 0:
                if verbose:
                    if timeout_s is None:
                        print(
                            f"[perception] 尚未看到管道，继续等待：{exc} (elapsed={elapsed:.1f} s)",
                            flush=True,
                        )
                    else:
                        print(
                            f"[perception] 尚未看到管道，继续等待：{exc} "
                            f"({elapsed:.1f}/{timeout_s:.1f} s)",
                            flush=True,
                        )
            if timeout_s is None:
                sleep_s = retry_interval_s
            else:
                sleep_s = min(retry_interval_s, max(0.0, timeout_s - elapsed))
            time.sleep(sleep_s)
