#!/usr/bin/env python3
"""Estimate the U009 object pose from Orbbec RGB-D and rank palm-grasp IK."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

import foundationpose_grasp
import grasp_camera

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CALIBRATION = ROOT / "camera_calibration/calibration.json"
DEFAULT_LIBRARY = ROOT / "conveyor_grasp_bundle/grasp_library/library.json"
DEFAULT_OBJECT = ROOT / "conveyor_grasp_bundle/grasp_library/object.json"


def resolve_grasp_data_path(path, label):
    """Resolve grasp-library files from cwd, workspace root, or the bundled library."""
    requested = Path(path).expanduser()
    candidates = [requested]
    if not requested.is_absolute():
        candidates.extend((
            ROOT / requested,
            ROOT / "conveyor_grasp_bundle" / "grasp_library" / requested.name,
        ))
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    # Older commands used a directory such as dn110mm-U009_grasp_library/.
    # Keep those commands usable when the workspace contains one unambiguous
    # file with the requested basename.
    matches = sorted(ROOT.rglob(requested.name))
    if len(matches) == 1 and matches[0].is_file():
        resolved = matches[0].resolve()
        print(f"[paths] {label}: {requested} -> {resolved}", flush=True)
        return resolved

    searched = ", ".join(str(candidate) for candidate in candidates)
    default_path = DEFAULT_LIBRARY if label == "library" else DEFAULT_OBJECT
    raise FileNotFoundError(
        f"{label} file not found: {requested}; searched {searched}; "
        f"bundled default is {default_path}"
    )


def candidate_priority_key(candidate, recommended_ids=()):
    """Return the stable quality ordering used after diversity selection."""
    recommended = set(recommended_ids)
    yaw = candidate.get("yaw_validation") or {}
    return (
        candidate.get("candidate_id") not in recommended,
        not bool(yaw.get("all_passed", False)),
        -int(yaw.get("passed", 0) or 0),
    )


def _candidate_pose(candidate):
    """Return object-frame position/quaternion, or None for malformed data."""
    try:
        position = np.asarray(candidate["position_object_m"], dtype=float).reshape(3)
        quaternion = np.asarray(candidate["quaternion_object_wxyz"], dtype=float).reshape(4)
    except (KeyError, TypeError, ValueError):
        return None
    norm = float(np.linalg.norm(quaternion))
    if not np.isfinite(position).all() or not np.isfinite(norm) or norm < 1e-9:
        return None
    return position, quaternion / norm


def _candidate_pose_distance(first, second):
    """Measure palm-pose diversity in object coordinates.

    Five centimeters of position displacement and a 180-degree orientation
    change contribute roughly one unit each. The metric is only used to spread
    the shortlist; IK remains the final reachability test.
    """
    first_pose = _candidate_pose(first)
    second_pose = _candidate_pose(second)
    if first_pose is None or second_pose is None:
        return 0.0
    first_position, first_quaternion = first_pose
    second_position, second_quaternion = second_pose
    position_term = float(np.linalg.norm(first_position - second_position) / 0.05)
    dot = float(np.clip(abs(np.dot(first_quaternion, second_quaternion)), 0.0, 1.0))
    rotation_term = 2.0 * math.acos(dot) / math.pi
    return math.hypot(position_term, rotation_term)


def _allocate_balanced_quotas(groups, limit):
    """Allocate a shortlist quota across grasp-mode/mouth groups."""
    keys = sorted(groups)
    quotas = {key: 0 for key in keys}
    if limit <= 0 or not keys:
        return quotas
    if limit < len(keys):
        # Preserve deterministic coverage when the caller requests fewer slots
        # than there are combinations: prioritize the largest groups.
        for key in sorted(keys, key=lambda item: (-len(groups[item]), item))[:limit]:
            quotas[key] = 1
        return quotas

    for key in keys:
        quotas[key] = 1
    remaining = limit - len(keys)
    while remaining:
        eligible = [key for key in keys if quotas[key] < len(groups[key])]
        if not eligible:
            break
        # Round-robin the extra slots so a large group cannot consume the
        # whole remainder before the other grasp combinations are represented.
        key = min(eligible, key=lambda item: (
            quotas[item],
            -len(groups[item]),
            item,
        ))
        quotas[key] += 1
        remaining -= 1
    return quotas


def _farthest_group_sample(group, quota, recommended_ids):
    """Pick a pose-diverse subset from one grasp-mode/mouth group."""
    if quota <= 0:
        return []
    ordered = sorted(group, key=lambda candidate: candidate_priority_key(candidate, recommended_ids))
    selected = [ordered[0]]
    remaining = ordered[1:]
    while remaining and len(selected) < quota:
        rank = {candidate.get("candidate_id", ""): index
                for index, candidate in enumerate(ordered)}
        next_candidate = max(
            remaining,
            key=lambda candidate: (
                min(_candidate_pose_distance(candidate, chosen) for chosen in selected),
                -rank.get(candidate.get("candidate_id", ""), len(ordered)),
            ),
        )
        selected.append(next_candidate)
        remaining.remove(next_candidate)
    return selected


def select_grasp_candidates(candidates, limit, recommended_ids=(), strategy="diverse"):
    """Select a fast, diverse IK shortlist from the full grasp library.

    ``ranked`` preserves the old prefix behavior. ``diverse`` guarantees
    balanced grasp-mode/mouth coverage and uses farthest-point sampling over
    object-frame palm position and orientation before restoring quality order.
    A non-positive limit means that the complete library is returned.
    """
    candidates = list(candidates)
    if not candidates:
        return []
    recommended_ids = set(recommended_ids)
    ordered = sorted(candidates, key=lambda candidate: candidate_priority_key(candidate, recommended_ids))
    if limit <= 0 or limit >= len(ordered) or strategy == "ranked":
        return ordered if limit <= 0 or limit >= len(ordered) else ordered[:limit]
    if strategy != "diverse":
        raise ValueError(f"unknown candidate selection strategy: {strategy}")

    groups = {}
    for candidate in ordered:
        group = (
            str(candidate.get("grasp_mode", "unknown")),
            str(candidate.get("mouth_id", "unknown")),
        )
        groups.setdefault(group, []).append(candidate)
    quotas = _allocate_balanced_quotas(groups, limit)
    selected = []
    for group in sorted(groups):
        selected.extend(_farthest_group_sample(groups[group], quotas[group], recommended_ids))

    # Keep the best validated candidates early for dynamic-scene IK, while the
    # selected set itself remains pose-diverse.
    selected.sort(key=lambda candidate: candidate_priority_key(candidate, recommended_ids))
    return selected


def candidate_group_counts(candidates):
    """Return deterministic grasp-mode/mouth counts for logging and tests."""
    counts = {}
    for candidate in candidates:
        key = f"{candidate.get('grasp_mode', 'unknown')}/{candidate.get('mouth_id', 'unknown')}"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def quat_wxyz_to_matrix(q):
    q = np.asarray(q, dtype=float).reshape(4)
    norm = np.linalg.norm(q)
    if not np.isfinite(norm) or norm < 1e-9:
        raise ValueError("Invalid quaternion")
    w, x, y, z = q / norm
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ])


def pose_matrix_to_zyx(T):
    """Convert a rigid transform to SDK Pose fields using extrinsic zyx."""
    from scipy.spatial.transform import Rotation

    transform = foundationpose_grasp.rigid_transform(T, "TCP pose")
    rz, ry, rx = Rotation.from_matrix(transform[:3, :3]).as_euler("zyx")
    return [*map(float, transform[:3, 3]), float(rx), float(ry), float(rz)]


def load_transform(path, key=None):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    value = data[key] if key and isinstance(data, dict) and key in data else data
    T = np.asarray(value, dtype=float)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError(f"{path} must contain a finite 4x4 transform")
    if not np.allclose(T[3], [0, 0, 0, 1], atol=1e-8):
        raise ValueError(f"{path}: invalid homogeneous-transform last row")
    R = T[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=2e-3) or np.linalg.det(R) < .998:
        raise ValueError(f"{path}: rotation is not a proper rotation matrix")
    return T


def _rpy_matrix(roll, pitch, yaw):
    """URDF fixed-axis RPY rotation: Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def flange_to_palm_transform(side):
    """A7 last-link -> O6 palm mount from the official combined A7/O6 URDF.

    Source joint: mount_hand_{left,right}_to_arm_{left,right}_wrist_mount in
    a7_o6_full.urdf. SDK A7 kinematics ends at the corresponding L7/R7 link.
    """
    if side == "left":
        xyz = [-0.0225000147, 0.0, -0.0685]
        rpy = [math.pi, 0.0, -math.pi / 2.0]
    elif side == "right":
        xyz = [-0.0225, 0.0, -0.0705]
        rpy = [math.pi, 0.0, math.pi / 2.0]
    else:
        raise ValueError("side must be 'left' or 'right'")
    T = np.eye(4)
    T[:3, :3] = _rpy_matrix(*rpy)
    T[:3, 3] = xyz
    return T


def palm_to_sdk_tcp_pose(T_base_palm, side, tcp_offset=(0.0, 0.0, 0.0)):
    """Convert a library palm target to the SDK TCP frame used by A7 IK/FK.

    SDK ``tcp_offset`` is translation-only from the last A7 URDF link. The
    palm mount has both translation and rotation, so first recover the target
    last-link pose from the official fixed mount, then append the SDK offset.
    """
    T_base_palm = np.asarray(T_base_palm, dtype=float)
    offset = np.asarray(tcp_offset, dtype=float).reshape(3)
    if T_base_palm.shape != (4, 4) or not np.isfinite(T_base_palm).all():
        raise ValueError("T_base_palm must be a finite 4x4 transform")
    if not np.isfinite(offset).all():
        raise ValueError("tcp_offset must contain three finite values")
    T_flange_tcp = np.eye(4)
    T_flange_tcp[:3, 3] = offset
    return T_base_palm @ np.linalg.inv(flange_to_palm_transform(side)) @ T_flange_tcp


def library_poses(T_base_object, library, object_data):
    mouths = {item["id"]: item for item in object_data["mouths"]}
    for c in library["candidates"]:
        T_object_palm = np.eye(4)
        T_object_palm[:3, :3] = quat_wxyz_to_matrix(c["quaternion_object_wxyz"])
        T_object_palm[:3, 3] = c["position_object_m"]
        T_base_palm = T_base_object @ T_object_palm
        outward_base = T_base_object[:3, :3] @ np.asarray(mouths[c["mouth_id"]]["outward_object"], dtype=float)
        outward_base /= np.linalg.norm(outward_base)
        yield c, T_base_palm, outward_base


def capture_rgbd(args, *, verbose=True):
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CameraInfo, Image

    import camera_view as camera

    context = rclpy.context.Context()
    rclpy.init(context=context)
    node = rclpy.create_node("pipe_grasp_rgbd_planner", context=context, enable_rosout=False)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(node)
    buffer = camera.RGBDPairBuffer()
    namespace = "/" + args.camera_name.strip("/")
    image_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
    info_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
    for kind in ("color", "depth"):
        topic = f"{namespace}/{kind}"
        node.create_subscription(Image, topic + "/image_raw",
                                 lambda msg, k=kind: buffer.push_image(k, msg), image_qos)
        node.create_subscription(CameraInfo, topic + "/camera_info",
                                 lambda msg, k=kind: buffer.push_info(k, msg), info_qos)
        if verbose:
            print(f"[camera] subscribed {topic}/image_raw and camera_info", flush=True)

    try:
        deadline = time.monotonic() + args.camera_timeout
        pair = None
        while time.monotonic() < deadline and pair is None:
            executor.spin_once(timeout_sec=.1)
            pair = buffer.pop()
        if pair is None:
            publishers = {f"{namespace}/{kind}/{suffix}": node.count_publishers(f"{namespace}/{kind}/{suffix}")
                          for kind in ("color", "depth") for suffix in ("image_raw", "camera_info")}
            raise TimeoutError(f"No synchronized RGB-D pair from {namespace} within {args.camera_timeout:g}s; "
                               f"buffer={buffer.diagnostics()}; publishers={publishers}")
        color_msg, depth_msg, color_info, depth_info = pair
        sizes = {(m.width, m.height, m.header.frame_id) for m in (color_msg, depth_msg, color_info, depth_info)}
        if len(sizes) != 1:
            raise RuntimeError(f"RGB/depth/CameraInfo are not aligned: {sorted(sizes)}")
        K = np.asarray(color_info.k, dtype=float).reshape(3, 3)
        if not np.allclose(K, np.asarray(depth_info.k, dtype=float).reshape(3, 3)):
            raise RuntimeError("RGB and registered-depth CameraInfo intrinsics differ")
        rgb = camera._decode_rgb(color_msg)
        depth = camera._decode_depth_m(depth_msg)
        delta_ms = abs(camera._stamp_ns(color_msg) - camera._stamp_ns(depth_msg)) / 1e6
        meta = {"frame_id": color_msg.header.frame_id, "K": K.tolist(),
                "rgb_depth_delta_ms": delta_ms, "stamp_ns": camera._stamp_ns(color_msg)}
        return rgb, depth, K, meta
    finally:
        executor.remove_node(node)
        executor.shutdown()
        node.destroy_node()
        context.try_shutdown()


def auto_pipe_points(rgb, depth_m, K, T_base_camera, support_z=None, belt_bounds=None,
                     *, belt_roi_px=None):
    """Find a light-colored object protruding above the nearest depth plane.

    Plane fitting and the 2-D detection are camera-frame operations; no manually
    supplied table height or robot-frame conveyor bounds are required. Optional
    support_z/belt_bounds can further gate the candidate in A7 base coordinates.
    belt_roi_px restricts both plane fitting and object candidates to the near
    conveyor region. If several sufficiently supported planes remain, the plane
    nearest to the camera is selected instead of the globally dominant plane.
    """
    import cv2

    rgb = np.asarray(rgb)
    depth_m = np.asarray(depth_m, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or depth_m.shape != rgb.shape[:2]:
        raise RuntimeError(f"RGB/depth shape mismatch: {rgb.shape} vs {depth_m.shape}")
    h, w = depth_m.shape
    roi = np.s_[:, :]
    if belt_roi_px is not None:
        left, top, right, bottom = belt_roi_px
        if not (0 <= left < right <= w and 0 <= top < bottom <= h):
            raise ValueError(f"--belt-roi {tuple(belt_roi_px)} is invalid for a {w}x{h} image")
        roi = np.s_[top:bottom, left:right]
    valid = np.isfinite(depth_m) & (depth_m > .12) & (depth_m < 3.0)
    plane_valid = np.zeros_like(valid)
    plane_valid[roi] = valid[roi]
    yy, xx = np.nonzero(plane_valid)
    if len(xx) < 500:
        raise RuntimeError("有效深度点太少，无法拟合传送带平面")
    z = depth_m[yy, xx].astype(float)
    camera_points = np.column_stack(((xx - K[0, 2]) * z / K[0, 0],
                                     (yy - K[1, 2]) * z / K[1, 1], z))

    # RANSAC support-plane search inside the near ROI. Subsample for bounded
    # runtime and use a fixed seed so a repeated still frame is reproducible.
    rng = np.random.default_rng(20261210)
    sample_ids = rng.choice(len(camera_points), min(12000, len(camera_points)), replace=False)
    cloud = camera_points[sample_ids]
    min_plane_inliers = max(250, int(.08 * len(cloud)))
    plane_candidates = []
    for _ in range(250):
        tri = cloud[rng.choice(len(cloud), 3, replace=False)]
        normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        norm = np.linalg.norm(normal)
        if norm < 1e-8:
            continue
        normal /= norm
        # Conveyor/table top is expected to face mostly toward the camera.
        if abs(normal[2]) < .55:
            continue
        offset = -float(normal @ tri[0])
        inliers = np.abs(cloud @ normal + offset) < .006
        count = int(inliers.sum())
        if count >= min_plane_inliers:
            # Camera optical +Z is range. Prefer the closest well-supported
            # plane, which is the foreground conveyor in this workstation.
            median_depth = float(np.median(cloud[inliers, 2]))
            plane_candidates.append((median_depth, count, inliers))
    if not plane_candidates:
        raise RuntimeError("未能从近处 ROI 的 RGB-D 中可靠找到传送带/桌面平面；检查深度质量和视角")
    max_count = max(item[1] for item in plane_candidates)
    # Do not accept a tiny closer patch as the support plane. A near plane must
    # retain at least half the support of the largest plane candidate.
    eligible = [item for item in plane_candidates
                if item[1] >= max(min_plane_inliers, int(.5 * max_count))]
    plane_median_depth, best_count, best_inliers = min(
        eligible, key=lambda item: (item[0], -item[1]))

    # Least-squares refine the consensus plane.
    plane_pts = cloud[best_inliers]
    plane_center = plane_pts.mean(axis=0)
    _, _, vh = np.linalg.svd(plane_pts - plane_center, full_matrices=False)
    normal = vh[-1]
    if normal[2] > 0:
        normal = -normal  # positive signed residual points from belt toward camera
    offset = -float(normal @ plane_center)
    plane_point_camera = -offset * normal
    plane_point_base = (np.asarray(T_base_camera, dtype=float)[:3, :3]
                        @ plane_point_camera
                        + np.asarray(T_base_camera, dtype=float)[:3, 3])
    signed_height = camera_points @ normal + offset
    protrudes = (signed_height > .007) & (signed_height < .22)

    base_points = camera_points @ T_base_camera[:3, :3].T + T_base_camera[:3, 3]
    if support_z is not None:
        protrudes &= (base_points[:, 2] >= support_z + .003) & (base_points[:, 2] <= support_z + .22)
    if belt_bounds is not None:
        x_min, x_max, y_min, y_max = map(float, belt_bounds)
        if not (x_min < x_max and y_min < y_max):
            raise ValueError("belt bounds must satisfy x_min < x_max and y_min < y_max")
        protrudes &= ((base_points[:, 0] >= x_min) & (base_points[:, 0] <= x_max)
                      & (base_points[:, 1] >= y_min) & (base_points[:, 1] <= y_max))

    # Require both a depth protrusion over the fitted plane and pale/neutral RGB;
    # this rejects specular color patches that lie on the conveyor plane.
    bright = rgb.min(axis=2) > 75
    neutral = (rgb.max(axis=2).astype(np.int16) - rgb.min(axis=2).astype(np.int16)) < 85
    protrusion_mask = np.zeros((h, w), dtype=np.uint8)
    protrusion_mask[yy[protrudes], xx[protrudes]] = 255
    color_mask = (bright & neutral).astype(np.uint8) * 255
    candidate_mask = cv2.bitwise_and(protrusion_mask[roi], color_mask[roi])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = np.zeros_like(protrusion_mask)
    mask[roi] = cv2.morphologyEx(candidate_mask, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    image_area = h * w
    candidates = [i for i in range(1, count)
                  if 40 <= stats[i, cv2.CC_STAT_AREA] <= .45 * image_area]
    if not candidates:
        raise RuntimeError("未找到高于传送带平面且颜色/深度连续的管子候选；检查深度图、管子颜色及平面拟合")
    # Among plane-separated pale components prefer the largest coherent object.
    component = max(candidates, key=lambda i: stats[i, cv2.CC_STAT_AREA])
    image_mask = labels == component
    selected = image_mask[yy, xx] & protrudes
    points = base_points[selected]
    if len(points) < 80:
        raise RuntimeError(f"管子候选有效深度点不足: {len(points)}")
    py, px = np.nonzero(image_mask)
    bbox = [int(px.min()), int(py.min()), int(px.max() - px.min() + 1),
            int(py.max() - py.min() + 1)]
    if len(points) > 12000:
        ids = np.linspace(0, len(points) - 1, 12000, dtype=int)
        points = points[ids]
    return points, {"segmentation": "nearest ROI RGB-D plane removal + pale connected protrusion",
                    "component_bbox_xywh": bbox, "depth_points": int(len(points)),
                    "plane_inliers": best_count, "plane_normal_camera": normal.tolist(),
                    "plane_point_camera_m": plane_point_camera.tolist(),
                    "plane_point_base_m": plane_point_base.tolist(),
                    "plane_normal_base": (
                        np.asarray(T_base_camera, dtype=float)[:3, :3] @ normal
                    ).tolist(),
                    "plane_median_depth_m": plane_median_depth,
                    "plane_selection": "nearest sufficiently supported plane in belt ROI",
                    "plane_protrusion_range_m": [.007, .22],
                    "provided_support_z_m": support_z,
                    "belt_bounds_base_m": belt_bounds,
                    "belt_roi_xyxy_px": belt_roi_px}


def get_rgbd_observation(args, T_base_camera, *, belt_roi_px=None,
                         expected_image_size=None, show_preview=True,
                         verbose=True):
    rgb, depth, K, meta = capture_rgbd(args, verbose=verbose)
    if meta["frame_id"] != args.camera_frame:
        raise RuntimeError(f"Image frame is {meta['frame_id']!r}, expected {args.camera_frame!r}")
    height, width = rgb.shape[:2]
    if expected_image_size is not None and (width, height) != expected_image_size:
        expected_width, expected_height = expected_image_size
        raise RuntimeError(
            f"Default belt ROI requires {expected_width}x{expected_height}, got {width}x{height}. "
            "Set --belt-roi for the current image size."
        )
    points, detection = auto_pipe_points(
        rgb, depth, K, T_base_camera, args.support_z, args.belt_bounds, belt_roi_px=belt_roi_px
    )
    meta.update(detection)
    if show_preview:
        import cv2
        preview = cv2.cvtColor(rgb.copy(), cv2.COLOR_RGB2BGR)
        bbox = detection["component_bbox_xywh"]
        if bbox:
            x, y, w, h = bbox
            cv2.rectangle(preview, (x, y), (x + w, y + h), (0, 165, 255), 2)
            cv2.putText(preview, "pipe candidate (RGB/depth)", (x, max(18, y - 7)),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 165, 255), 2, cv2.LINE_AA)
        cv2.putText(preview, f"auto pipe: {detection['segmentation']}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, .48, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(preview, f"auto pipe: {detection['segmentation']}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, .48, (0, 255, 0), 1, cv2.LINE_AA)
        depth_vis = np.clip(depth / 2.0 * 255, 0, 255).astype(np.uint8)
        depth_vis[~np.isfinite(depth) | (depth <= 0)] = 0
        depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_TURBO)
        cv2.imshow("Orbbec RGB-D | automatic pipe detection", np.hstack((preview, depth_vis)))
        cv2.waitKey(1200)  # brief non-interactive preview; never waits for Enter
    if verbose:
        print(f"[detect] automatic segmentation (candidate only): {detection}", flush=True)
    return points, meta, rgb, depth, K


def project_model_bbox(vertices_object, T_base_object, T_base_camera, K, image_shape):
    """Project the full CAD mesh to an RGB bounding box after a successful fit."""
    T_camera_object = np.linalg.inv(T_base_camera) @ T_base_object
    points_camera = np.asarray(vertices_object) @ T_camera_object[:3, :3].T + T_camera_object[:3, 3]
    visible = np.isfinite(points_camera).all(axis=1) & (points_camera[:, 2] > .02)
    if np.count_nonzero(visible) < 8:
        return None
    p = points_camera[visible]
    u = K[0, 0] * p[:, 0] / p[:, 2] + K[0, 2]
    v = K[1, 1] * p[:, 1] / p[:, 2] + K[1, 2]
    height, width = image_shape[:2]
    x0 = int(np.clip(np.floor(u.min()), 0, width - 1))
    y0 = int(np.clip(np.floor(v.min()), 0, height - 1))
    x1 = int(np.clip(np.ceil(u.max()), 0, width - 1))
    y1 = int(np.clip(np.ceil(v.max()), 0, height - 1))
    if x1 <= x0 or y1 <= y0:
        return None
    return [x0, y0, x1 - x0, y1 - y0]


def show_palm_pose(T_base_camera, T_base_palm, candidate_id, pipe_bbox, cad_bbox,
                   camera_name, camera_frame, timeout, *, require_enter=True):
    """Show the selected palm pose and return after operator confirmation.

    Enter confirms the displayed pose and returns ``True``.  Q/Esc cancels the
    pending grasp and returns ``False``.  The window stays on the live RGB-D
    stream while the operator checks the target, palm origin and axes.
    """
    import cv2
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CameraInfo, Image
    import camera_view as camera

    context = rclpy.context.Context()
    rclpy.init(context=context)
    node = rclpy.create_node("pipe_grasp_palm_preview", context=context, enable_rosout=False)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(node)
    buffer = camera.RGBDPairBuffer()
    namespace = "/" + camera_name.strip("/")
    image_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
    info_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
    for kind in ("color", "depth"):
        topic = f"{namespace}/{kind}"
        node.create_subscription(Image, topic + "/image_raw",
                                 lambda msg, k=kind: buffer.push_image(k, msg), image_qos)
        node.create_subscription(CameraInfo, topic + "/camera_info",
                                 lambda msg, k=kind: buffer.push_info(k, msg), info_qos)

    T_camera_palm = np.linalg.inv(T_base_camera) @ T_base_palm
    origin = T_camera_palm[:3, 3]
    if origin[2] <= 0:
        executor.remove_node(node)
        executor.shutdown()
        node.destroy_node()
        context.try_shutdown()
        raise RuntimeError("Selected palm pose projects behind the camera")



    def project(point, K):
        x, y, z = point
        return (int(round(K[0, 0] * x / z + K[0, 2])),
                int(round(K[1, 1] * y / z + K[1, 2])))

    deadline = time.monotonic() + timeout
    shown = False
    title = "Live Orbbec RGB-D | projected palm pose"
    palm_xyz = np.asarray(T_base_palm, dtype=float)[:3, 3]
    print(
        "[preview] 等待实时 RGB-D；白点是 palm 原点，RGB 三轴表示 palm 姿态；"
        "按 Enter 确认抓取，按 q/Esc 取消。",
        flush=True,
    )
    # Create the window before the first synchronized pair arrives.  This
    # makes camera startup delays visible instead of looking like an
    # immediate operator cancellation.
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    waiting = np.zeros((180, 640, 3), dtype=np.uint8)
    cv2.putText(waiting, "Waiting for RGB-D...", (30, 92),
                cv2.FONT_HERSHEY_SIMPLEX, .9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imshow(title, waiting)
    cv2.waitKey(1)
    try:
        while rclpy.ok(context=context):
            executor.spin_once(timeout_sec=.03)
            pair = buffer.pop()
            if pair is not None:
                color_msg, depth_msg, color_info, depth_info = pair
                if color_msg.header.frame_id != camera_frame or depth_msg.header.frame_id != camera_frame:
                    raise RuntimeError(f"Live RGB-D frame differs from expected {camera_frame!r}")
                rgb = camera._decode_rgb(color_msg)
                depth_m = camera._decode_depth_m(depth_msg)
                K = np.asarray(color_info.k, dtype=float).reshape(3, 3)
                if not np.allclose(K, np.asarray(depth_info.k, dtype=float).reshape(3, 3)):
                    raise RuntimeError("Live RGB and registered-depth intrinsics differ")
                annotated = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                if pipe_bbox is not None:
                    bx, by, bw, bh = map(int, pipe_bbox)
                    cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), (0, 165, 255), 1)
                    cv2.putText(annotated, "RGB candidate", (bx, max(18, by - 7)),
                                cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 165, 255), 1, cv2.LINE_AA)
                if cad_bbox is not None:
                    cx, cy, cw, ch = map(int, cad_bbox)
                    cv2.rectangle(annotated, (cx, cy), (cx + cw, cy + ch), (0, 255, 0), 2)
                    cv2.putText(annotated, "CAD model extent", (cx, min(annotated.shape[0] - 5, cy + 20)),
                                cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 0), 2, cv2.LINE_AA)
                origin_px = project(origin, K)
                cv2.circle(annotated, origin_px, 7, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(annotated, origin_px, 5, (0, 0, 0), 1, cv2.LINE_AA)
                # Palm-frame x/y/z axes are rendered red/green/blue.
                colors = ((0, 0, 255), (0, 200, 0), (255, 80, 0))
                for i, (color, label) in enumerate(zip(colors, ("X", "Y", "Z"))):
                    endpoint = origin + T_camera_palm[:3, i] * .05
                    if endpoint[2] > .02:
                        end_px = project(endpoint, K)
                        cv2.arrowedLine(annotated, origin_px, end_px, color, 3, cv2.LINE_AA, tipLength=.2)
                        cv2.putText(annotated, label, end_px, cv2.FONT_HERSHEY_SIMPLEX,
                                    .55, color, 2, cv2.LINE_AA)
                cv2.putText(annotated, f"palm: {candidate_id}", (12, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(annotated, f"palm: {candidate_id}", (12, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(annotated, "white dot = palm origin | axes = palm orientation", (12, 54),
                            cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(
                    annotated,
                    "palm base xyz: " + " ".join(f"{value:+.3f}" for value in palm_xyz),
                    (12, 78), cv2.FONT_HERSHEY_SIMPLEX, .46, (255, 255, 255), 1, cv2.LINE_AA,
                )
                cv2.putText(
                    annotated,
                    "ENTER = confirm grasp | Q/ESC = cancel",
                    (12, 102), cv2.FONT_HERSHEY_SIMPLEX, .50, (0, 255, 255), 2, cv2.LINE_AA,
                )
                depth_vis = np.clip(depth_m / 2.0 * 255, 0, 255).astype(np.uint8)
                depth_vis[~np.isfinite(depth_m) | (depth_m <= 0)] = 0
                depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_TURBO)
                cv2.imshow(title, np.hstack((annotated, depth_vis)))
                shown = True
            if shown:
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    print("[preview] operator cancelled the grasp.", flush=True)
                    return False
                if require_enter and key in (10, 13):
                    print("[preview] operator confirmed the displayed palm pose.", flush=True)
                    return True
                if not require_enter and key in (10, 13):
                    return True
            if not shown and time.monotonic() >= deadline:
                raise TimeoutError(f"No live RGB-D pairs received within {timeout:g}s")
    finally:
        cv2.destroyAllWindows()
        executor.remove_node(node)
        executor.shutdown()
        node.destroy_node()
        context.try_shutdown()

def show_intercept_preview(T_base_camera, T_base_object,
                           observed_object_pose, intercept_xy,
                           pipe_bbox, camera_name, camera_frame, timeout,
                           *, observed_center_base=None,
                           predicted_center_base=None,
                           intercept_z_base_m=None,
                           require_enter=True):
    """Show the configured base-XY interception corridor on live RGB-D.

    The corridor is a palm-space XY rectangle.  Its RGB projection uses the
    current estimated object height as a visualization plane, so the overlay
    is intended to diagnose the interception geometry before IK, rather than
    replace the final candidate-specific palm projection.
    """
    import cv2
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CameraInfo, Image
    import camera_view as camera

    values = np.asarray(intercept_xy, dtype=float).reshape(-1)
    if values.shape != (4,) or not np.isfinite(values).all():
        raise ValueError("intercept_xy must be finite [x_min,x_max,y_min,y_max]")
    x_min, x_max, y_min, y_max = map(float, values)
    if not x_min < x_max or not y_min < y_max:
        raise ValueError("intercept_xy must satisfy x_min<x_max and y_min<y_max")

    T_camera_base = np.linalg.inv(np.asarray(T_base_camera, dtype=float))
    T_object = np.asarray(T_base_object, dtype=float)
    T_observed = np.asarray(observed_object_pose, dtype=float)
    if (T_object.shape != (4, 4) or T_observed.shape != (4, 4)
            or not np.isfinite(T_object).all()
            or not np.isfinite(T_observed).all()):
        raise ValueError("object poses must be finite 4x4 transforms")

    # The configured rectangle is in palm XY. Use a palm-height plane when
    # available; the CAD object origin can project near the pipe edge.
    z = (float(intercept_z_base_m)
         if intercept_z_base_m is not None else float(T_object[2, 3]))
    rectangle_base = np.array([
        [x_min, y_min, z],
        [x_max, y_min, z],
        [x_max, y_max, z],
        [x_min, y_max, z],
    ], dtype=float)
    observed_center = (np.asarray(observed_center_base, dtype=float).reshape(3)
                       if observed_center_base is not None
                       else T_observed[:3, 3])
    predicted_center = (np.asarray(predicted_center_base, dtype=float).reshape(3)
                        if predicted_center_base is not None
                        else T_object[:3, 3])
    if (not np.isfinite(observed_center).all()
            or not np.isfinite(predicted_center).all()):
        raise ValueError("preview centers must be finite 3-vectors")

    def to_camera(points_base):
        points = np.asarray(points_base, dtype=float)
        return points @ T_camera_base[:3, :3].T + T_camera_base[:3, 3]

    rectangle_camera = to_camera(rectangle_base)
    predicted_camera = to_camera(predicted_center)
    observed_camera = to_camera(observed_center)
    intercept_center_camera = to_camera(
        np.array([(x_min + x_max) * .5, (y_min + y_max) * .5, z], dtype=float))

    def project(point, K):
        x, y, depth = point
        if depth <= .02 or not np.isfinite(point).all():
            return None
        return (int(round(K[0, 0] * x / depth + K[0, 2])),
                int(round(K[1, 1] * y / depth + K[1, 2])))

    context = rclpy.context.Context()
    rclpy.init(context=context)
    node = rclpy.create_node("pipe_grasp_intercept_preview", context=context,
                             enable_rosout=False)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(node)
    buffer = camera.RGBDPairBuffer()
    namespace = "/" + camera_name.strip("/")
    image_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
    info_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
    for kind in ("color", "depth"):
        topic = f"{namespace}/{kind}"
        node.create_subscription(Image, topic + "/image_raw",
                                 lambda msg, k=kind: buffer.push_image(k, msg), image_qos)
        node.create_subscription(CameraInfo, topic + "/camera_info",
                                 lambda msg, k=kind: buffer.push_info(k, msg), info_qos)

    deadline = time.monotonic() + timeout
    shown = False
    title = "Live Orbbec RGB-D | interception corridor"
    print(
        "[preview] IK 未找到解；显示 RGB-D 拦截区域。"
        "绿色框是 palm XY 拦截区投影，黄色点是当前管道中心，"
        "红色点是预测中心；按 Enter/q 继续或关闭。",
        flush=True,
    )
    try:
        while rclpy.ok(context=context):
            executor.spin_once(timeout_sec=.03)
            pair = buffer.pop()
            if pair is not None:
                color_msg, depth_msg, color_info, depth_info = pair
                if (color_msg.header.frame_id != camera_frame
                        or depth_msg.header.frame_id != camera_frame):
                    raise RuntimeError(
                        f"Live RGB-D frame differs from expected {camera_frame!r}")
                rgb = camera._decode_rgb(color_msg)
                depth_m = camera._decode_depth_m(depth_msg)
                K = np.asarray(color_info.k, dtype=float).reshape(3, 3)
                if not np.allclose(K, np.asarray(depth_info.k, dtype=float).reshape(3, 3)):
                    raise RuntimeError("Live RGB and registered-depth intrinsics differ")
                annotated = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

                if pipe_bbox is not None:
                    bx, by, bw, bh = map(int, pipe_bbox)
                    cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh),
                                  (0, 165, 255), 2)
                    cv2.putText(annotated, "RGB-D pipe candidate",
                                (bx, max(18, by - 7)), cv2.FONT_HERSHEY_SIMPLEX,
                                .48, (0, 165, 255), 1, cv2.LINE_AA)

                polygon = []
                for point in rectangle_camera:
                    projected = project(point, K)
                    if projected is not None:
                        polygon.append(projected)
                if len(polygon) == 4:
                    cv2.polylines(annotated, [np.asarray(polygon, dtype=np.int32)],
                                  True, (0, 255, 0), 3, cv2.LINE_AA)
                    cv2.putText(annotated, "palm XY intercept region",
                                polygon[0], cv2.FONT_HERSHEY_SIMPLEX, .5,
                                (0, 255, 0), 2, cv2.LINE_AA)
                intercept_center_px = project(intercept_center_camera, K)
                if intercept_center_px is not None:
                    cv2.drawMarker(annotated, intercept_center_px, (0, 255, 0),
                                   cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA)

                predicted_px = project(predicted_camera, K)
                observed_px = project(observed_camera, K)
                if observed_px is not None:
                    cv2.circle(annotated, observed_px, 7, (0, 255, 255), -1,
                               cv2.LINE_AA)
                    cv2.putText(annotated, "RGB-D component center",
                                (observed_px[0] + 8, observed_px[1] - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, .48, (0, 255, 255),
                                2, cv2.LINE_AA)
                if predicted_px is not None:
                    cv2.circle(annotated, predicted_px, 7, (0, 0, 255), -1,
                               cv2.LINE_AA)
                    cv2.putText(annotated, "predicted center",
                                (predicted_px[0] + 8, predicted_px[1] + 18),
                                cv2.FONT_HERSHEY_SIMPLEX, .48, (0, 0, 255),
                                2, cv2.LINE_AA)
                if observed_px is not None and predicted_px is not None:
                    cv2.arrowedLine(annotated, observed_px, predicted_px,
                                    (0, 0, 255), 2, cv2.LINE_AA,
                                    tipLength=.2)

                cv2.putText(annotated,
                            f"intercept XY: x=[{x_min:.3f},{x_max:.3f}] "
                            f"y=[{y_min:.3f},{y_max:.3f}] m",
                            (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .52,
                            (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(annotated,
                            "green=palm intercept region | yellow=RGB-D center | red=predicted",
                            (12, 52), cv2.FONT_HERSHEY_SIMPLEX, .45,
                            (255, 255, 255), 1, cv2.LINE_AA)
                depth_vis = np.clip(depth_m / 2.0 * 255, 0, 255).astype(np.uint8)
                depth_vis[~np.isfinite(depth_m) | (depth_m <= 0)] = 0
                depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_TURBO)
                if depth_vis.shape[:2] == annotated.shape[:2]:
                    combined = np.hstack((annotated, depth_vis))
                else:
                    combined = annotated
                cv2.imshow(title, combined)
                shown = True
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    return False
                if key in (10, 13) or not require_enter:
                    return True
            if not shown and time.monotonic() >= deadline:
                raise TimeoutError(f"No live RGB-D pairs received within {timeout:g}s")
    finally:
        cv2.destroyAllWindows()
        executor.remove_node(node)
        executor.shutdown()
        node.destroy_node()
        context.try_shutdown()
def production_candidate_eligible(candidate):
    """Keep only candidates with complete multi-finger hold evidence."""
    if not isinstance(candidate, dict) or not isinstance(candidate.get("control"), dict):
        return False
    lift = candidate.get("lift_test") or {}
    yaw = candidate.get("yaw_validation") or {}
    trials = yaw.get("trials")
    if (lift.get("success") is not True
            or lift.get("thumb_contact_throughout_hold") is not True
            or not isinstance(lift.get("min_hold_matching_fingers"), int)
            or lift["min_hold_matching_fingers"] < 2
            or yaw.get("all_passed") is not True
            or not isinstance(trials, list)
            or not trials):
        return False
    return all(
        isinstance(trial, dict)
        and trial.get("success") is True
        and trial.get("thumb_contact_throughout_hold") is True
        and isinstance(trial.get("min_hold_matching_fingers"), int)
        and trial["min_hold_matching_fingers"] >= 2
        for trial in trials
    )


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    foundationpose_grasp.add_arguments(p)
    grasp_camera.add_arguments(p)
    p.add_argument("--camera-name", default="gemini")
    p.add_argument("--camera-frame", default="gemini_color_optical_frame")
    p.add_argument("--camera-timeout", type=float, default=10.)
    p.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    p.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    p.add_argument("--object", type=Path, default=DEFAULT_OBJECT)
    p.add_argument("--support-z", type=float, default=None,
                   help="rgbd-cad backend: optional table height in A7 base frame, meters")
    p.add_argument("--belt-bounds", nargs=4, type=float, metavar=("X_MIN", "X_MAX", "Y_MIN", "Y_MAX"),
                   help="rgbd-cad backend: optional conveyor bounds in A7 base frame, meters")
    p.add_argument("--can", default="can1")
    p.add_argument("--side", choices=("left", "right"), default="left")
    p.add_argument("--tcp", nargs=3, type=float, default=[0., 0., 0.], metavar=("DX", "DY", "DZ"),
                   help="Additional SDK TCP translation from the last A7 URDF link (m); library palm mount transform is applied automatically")
    p.add_argument("--pregrasp-distance", type=float, default=.08)
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--candidate-limit", type=int, default=0,
                   help="Maximum library candidates to search; 0 searches the full library")
    p.add_argument("--candidate-selection", choices=("diverse", "ranked"), default="diverse",
                   help="Shortlist strategy: balanced pose-diverse sampling or legacy ranked prefix")
    p.add_argument("--max-fit-rms-mm", type=float, default=3.5,
                   help="rgbd-cad backend: maximum surface-fit RMS in millimeters")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    with grasp_camera.session(args):
        return run_plan(args)


def run_plan(args):
    if (args.top <= 0 or args.candidate_limit < 0 or args.camera_timeout <= 0
            or args.pregrasp_distance <= 0 or args.max_fit_rms_mm <= 0):
        raise SystemExit("top, timeout, pregrasp-distance and fit threshold must be positive; candidate-limit must be nonnegative")
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    camera_meta = calibration.get("camera", {})
    if camera_meta.get("frame_id") != args.camera_frame:
        raise RuntimeError(f"Calibration camera frame {camera_meta.get('frame_id')!r} differs from {args.camera_frame!r}")
    T_base_camera = load_transform(args.calibration, "T_base_camera")
    args.library = resolve_grasp_data_path(args.library, "library")
    args.object = resolve_grasp_data_path(args.object, "object")
    library = json.loads(args.library.read_text(encoding="utf-8"))
    object_data = json.loads(args.object.read_text(encoding="utf-8"))
    if library.get("hand_side") != args.side:
        raise RuntimeError(f"Grasp library hand_side={library.get('hand_side')!r}, requested {args.side!r}")
    if library.get("object_id") != object_data.get("object_id"):
        raise RuntimeError("Grasp library and object geometry IDs differ")
    if library["frames"].get("palm_frame") != "lh_hand_base_link (wrist_mount origin)":
        raise RuntimeError("Unexpected palm frame in grasp library")

    print("[SAFETY] Read-only: no arm enable/move or hand command is sent.", flush=True)
    print(f"[perception] {args.perception} object={library['object_id']}", flush=True)
    print("[calibration] residuals:", calibration.get("residuals", {}), flush=True)
    print("[warning] external calibration independently validated:", calibration.get("independent_validation_passed", False), flush=True)
    print("[warning] IK reachability is not path collision checking; do not execute this output as a motion command.", flush=True)

    sys.path.insert(0, str(ROOT / "conveyor_grasp_bundle/scripts"))
    from conveyor_dn110 import fit_elbow, geometry

    if args.perception == "foundationpose":
        T_base_object, camera_evidence, rgb, depth_m, K = foundationpose_grasp.estimate(
            args, T_base_camera, object_data)
    else:
        points, camera_evidence, rgb, depth_m, K = get_rgbd_observation(args, T_base_camera)
        T_base_object_rotation_origin, R_base_object, fit_evidence = fit_elbow(
            points, args.support_z, max_surface_rms=args.max_fit_rms_mm / 1000.0)
        T_base_object = np.eye(4)
        T_base_object[:3, :3] = R_base_object
        T_base_object[:3, 3] = T_base_object_rotation_origin
        print("[rgbd] capture:", json.dumps(camera_evidence, ensure_ascii=False), flush=True)
        fit_evidence["confidence"] = ("good" if fit_evidence["surface_rms_m"] <= .0035 else "weak_visual_only")
        fit_evidence["configured_max_surface_rms_mm"] = args.max_fit_rms_mm
        print("[fit] CAD registration:", json.dumps(fit_evidence, ensure_ascii=False), flush=True)
        if fit_evidence["confidence"] == "weak_visual_only":
            raise RuntimeError("CAD registration RMS exceeds 3.5 mm; refusing to produce a palm pose. Improve segmentation/calibration and retry")
    print("[fit] T_base_object:", np.array2string(T_base_object, precision=5), flush=True)
    _, object_vertices, _ = geometry()
    cad_bbox = project_model_bbox(object_vertices, T_base_object, T_base_camera, K, rgb.shape)
    print(f"[overlay] CAD-fit projected RGB bbox xywh={cad_bbox}; orange box is RGB candidate", flush=True)

    try:
        from linkerbot_arm import A7, Pose
        import goto_pose as goto
    except ImportError as exc:
        raise RuntimeError("source ROS 2 and use linkerbot-arm-jazzy venv to import linkerbot_arm") from exc
    arm = A7(side=args.side, interface_name=args.can, tcp_offset=args.tcp, world_frame="urdf")
    try:
        current_pose = arm.get_pose()
        current_angles = list(arm.get_angles())
        limits = arm.get_joint_limits()
        print("[robot] current TCP:", np.round([current_pose.x, current_pose.y, current_pose.z,
              current_pose.rx, current_pose.ry, current_pose.rz], 5).tolist())
        recommended = set(library.get("recommended_candidate_ids", []))
        production_candidates = [
            candidate for candidate in library["candidates"]
            if production_candidate_eligible(candidate)
        ]
        candidates = select_grasp_candidates(
            production_candidates,
            args.candidate_limit,
            recommended,
            args.candidate_selection,
        )
        print(
            f"[plan] production candidates={len(production_candidates)}/{len(library['candidates'])}; "
            f"searching {len(candidates)}",
            flush=True,
        )
        diagnostics = {"tested": 0, "pregrasp_ik_failed": 0, "grasp_ik_failed": 0, "passed": 0}
        ranked = []
        for candidate, T_base_palm, outward in library_poses(T_base_object, {**library, "candidates": candidates}, object_data):
            diagnostics["tested"] += 1
            if diagnostics["tested"] % 100 == 0:
                print("[plan] IK progress:", json.dumps(diagnostics), flush=True)
            pre = T_base_palm.copy()
            pre[:3, 3] += args.pregrasp_distance * outward
            pre_tcp = palm_to_sdk_tcp_pose(pre, args.side, args.tcp)
            grasp_tcp = palm_to_sdk_tcp_pose(T_base_palm, args.side, args.tcp)
            pre_ik = goto._solve_ik(arm, Pose.from_list(pose_matrix_to_zyx(pre_tcp)), current_angles, current_angles, limits)
            if pre_ik is None:
                diagnostics["pregrasp_ik_failed"] += 1
                continue
            dpre, pre_q, pre_pos_err, pre_rot_err, _ = pre_ik
            grasp_ik = goto._solve_ik(arm, Pose.from_list(pose_matrix_to_zyx(grasp_tcp)), pre_q, pre_q, limits)
            if grasp_ik is None:
                diagnostics["grasp_ik_failed"] += 1
                continue
            dgrasp, _, grasp_pos_err, grasp_rot_err, _ = grasp_ik
            diagnostics["passed"] += 1
            ranked.append((dpre + .35*dgrasp, candidate, pre, T_base_palm, dpre, dgrasp,
                           pre_pos_err, pre_rot_err, grasp_pos_err, grasp_rot_err))
        ranked.sort(key=lambda x: x[0])
        print("[plan] IK diagnostics:", json.dumps(diagnostics), flush=True)
        if not ranked:
            print("[plan] object bounds center in SDK base (m):",
                  (T_base_object[:3, :3] @ np.mean(object_data["bounds_object_m"], axis=0)
                   + T_base_object[:3, 3]).tolist(), flush=True)
            print("[plan] no palm-library candidate passed sequential pregrasp/grasp IK; "
                  "verify measured camera extrinsics, pipe placement and required wrist orientation", file=sys.stderr)
            return 2
        print(f"[plan] reachable candidates={len(ranked)}; top {min(args.top, len(ranked))}:")
        for row in ranked[:args.top]:
            score, c, pre, grasp, dpre, dgrasp, ppe, pree, gpe, gree = row
            print(json.dumps({
                "candidate": c["candidate_id"], "mode": c["grasp_mode"], "mouth": c["mouth_id"],
                "score_joint_rad": score,
                "pregrasp_palm_zyx": pose_matrix_to_zyx(pre),
                "grasp_palm_zyx": pose_matrix_to_zyx(grasp),
                "pregrasp_tcp_zyx": pose_matrix_to_zyx(palm_to_sdk_tcp_pose(pre, args.side, args.tcp)),
                "grasp_tcp_zyx": pose_matrix_to_zyx(palm_to_sdk_tcp_pose(grasp, args.side, args.tcp)),
                "pregrasp_joint_delta_rad": dpre, "grasp_joint_delta_rad": dgrasp,
                "pregrasp_fk_error_mm_deg": [ppe*1000, math.degrees(pree)],
                "grasp_fk_error_mm_deg": [gpe*1000, math.degrees(gree)],
            }, ensure_ascii=False), flush=True)
        show_palm_pose(T_base_camera, ranked[0][3], ranked[0][1]["candidate_id"],
                       camera_evidence.get("component_bbox_xywh"), cad_bbox,
                       args.camera_name, args.camera_frame, args.camera_timeout)
        return 0
    finally:
        try:
            arm.close()
        except Exception:
            pass


if __name__ == "__main__":
    try:
        if not any(option in sys.argv[1:] for option in ("-h", "--help")):
            grasp_camera.prepare_environment()
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit("Interrupted")
    except Exception as exc:
        print(f"[plan] ERROR: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1)
