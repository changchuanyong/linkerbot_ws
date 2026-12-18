"""Depth sampling and RGB optical-frame coordinates; all distances in millimetres."""

import math
import cv2
import numpy as np


def pixel_ray(u, v, calibration):
    """Return undistorted normalized RGB image coordinates, using SDK calibration."""
    fx, fy = float(calibration["fx"]), float(calibration["fy"])
    cx, cy = float(calibration["cx"]), float(calibration["cy"])
    if not all(math.isfinite(x) for x in (fx, fy, cx, cy)) or fx <= 0 or fy <= 0:
        raise ValueError("invalid_intrinsics")
    coefficients = calibration.get("distortion", [])
    if coefficients and any(abs(float(x)) > 1e-12 for x in coefficients):
        model = calibration.get("distortion_model", "").lower()
        if not any(x in model for x in ("brown_conrady", "brownconrady", "rational")) or any(
            x in model for x in ("inverse", "modified")
        ):
            raise ValueError("unsupported_distortion_model")
        matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        point = cv2.undistortPoints(
            np.array([[[u, v]]], np.float64), matrix, np.array(coefficients, np.float64)
        )[0, 0]
        if not np.isfinite(point).all():
            raise ValueError("invalid_undistorted_ray")
        return float(point[0]), float(point[1])
    return (u - cx) / fx, (v - cy) / fy


def add_center_coordinates(
    detection,
    image_shape,
    depth_mm=None,
    calibration=None,
    radius=5,
    min_depth_mm=100,
    max_depth_mm=6000,
    min_samples=9,
    min_valid_ratio=0.3,
    max_spread_mm=80,
):
    """Attach a median-depth estimate to the bbox-center ray, never invent missing Z."""
    h, w = image_shape[:2]
    x1, y1, x2, y2 = detection["xyxy"]
    u = float(np.clip((x1 + x2) / 2, 0, w - 1))
    v = float(np.clip((y1 + y2) / 2, 0, h - 1))
    detection.update(
        center_uv_px=[u, v],
        depth_mm=None,
        xyz_camera_mm=None,
        coordinate_frame="color_camera_optical",
        depth_status="no_depth",
        depth_valid_samples=0,
        depth_valid_ratio=0.0,
        depth_spread_p90_p10_mm=None,
        depth_sample_roi_xyxy=None,
    )
    if depth_mm is None:
        return detection
    if depth_mm.shape != (h, w):
        detection["depth_status"] = "alignment_size_mismatch"
        return detection
    if calibration is None:
        detection["depth_status"] = "no_intrinsics"
        return detection
    if calibration.get("width") != w or calibration.get("height") != h:
        detection["depth_status"] = "intrinsics_size_mismatch"
        return detection
    # Keep the sampling window within both the actual image and the visible bbox.
    center_x, center_y = int(round(u)), int(round(v))
    left = max(0, math.ceil(x1), center_x - radius)
    right = min(w, math.ceil(x2), center_x + radius + 1)
    top = max(0, math.ceil(y1), center_y - radius)
    bottom = min(h, math.ceil(y2), center_y + radius + 1)
    detection["depth_sample_roi_xyxy"] = [left, top, right, bottom]
    if right <= left or bottom <= top:
        detection["depth_status"] = "empty_center_roi"
        return detection
    roi = depth_mm[top:bottom, left:right]
    valid = roi[np.isfinite(roi) & (roi >= min_depth_mm) & (roi <= max_depth_mm)]
    n = int(valid.size)
    fraction = n / roi.size
    detection.update(depth_valid_samples=n, depth_valid_ratio=float(fraction))
    if n < min_samples or fraction < min_valid_ratio:
        detection["depth_status"] = "insufficient_valid_depth"
        return detection
    spread = float(np.percentile(valid, 90) - np.percentile(valid, 10))
    detection["depth_spread_p90_p10_mm"] = spread
    if spread > max_spread_mm:
        detection["depth_status"] = "mixed_depth_or_noisy"
        return detection
    z = float(np.median(valid))
    try:
        rx, ry = pixel_ray(u, v, calibration)
    except (ValueError, KeyError, TypeError, cv2.error) as error:
        detection["depth_status"] = (
            str(error) if isinstance(error, ValueError) else "invalid_intrinsics"
        )
        return detection
    xyz = [float(rx * z), float(ry * z), z]
    if not all(math.isfinite(x) for x in xyz):
        detection["depth_status"] = "nonfinite_xyz"
        return detection
    detection.update(depth_mm=z, xyz_camera_mm=xyz, depth_status="valid")
    return detection
