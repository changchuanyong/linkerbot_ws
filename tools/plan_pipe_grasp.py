#!/usr/bin/env python3
"""Fit the guiji DN110 CAD model to Orbbec RGB-D and rank palm-grasp IK (read-only)."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CALIBRATION = ROOT / "camera_calibration/calibration.json"
DEFAULT_LIBRARY = ROOT / "conveyor_grasp_bundle/grasp_library/library.json"
DEFAULT_OBJECT = ROOT / "conveyor_grasp_bundle/grasp_library/object.json"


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
    R = np.asarray(T, dtype=float)[:3, :3]
    sy = float(np.clip(-R[2, 0], -1.0, 1.0))
    ry = math.asin(sy)
    if abs(math.cos(ry)) > 1e-7:
        rx = math.atan2(R[2, 1], R[2, 2])
        rz = math.atan2(R[1, 0], R[0, 0])
    else:
        rx = 0.0
        rz = math.atan2(-R[0, 1], R[1, 1])
    return [*map(float, T[:3, 3]), rx, ry, rz]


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


def capture_rgbd(args):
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
    image_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
    info_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
    for kind in ("color", "depth"):
        topic = f"{namespace}/{kind}"
        node.create_subscription(Image, topic + "/image_raw",
                                 lambda msg, k=kind: buffer.push_image(k, msg), image_qos)
        node.create_subscription(CameraInfo, topic + "/camera_info",
                                 lambda msg, k=kind: buffer.push_info(k, msg), info_qos)
        print(f"[camera] subscribed {topic}/image_raw and camera_info", flush=True)

    try:
        deadline = time.monotonic() + args.camera_timeout
        pair = None
        while time.monotonic() < deadline and pair is None:
            executor.spin_once(timeout_sec=.1)
            pair = buffer.pop()
        if pair is None:
            raise TimeoutError(f"No synchronized RGB-D pair from {namespace} within {args.camera_timeout:g}s")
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
    """Find a light-colored object protruding above the dominant depth plane.

    Plane fitting and the 2-D detection are camera-frame operations; no manually
    supplied table height or robot-frame conveyor bounds are required. Optional
    support_z/belt_bounds can further gate the candidate in A7 base coordinates.
    belt_roi_px restricts candidates in the RGB image after full-frame plane fitting.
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
    yy, xx = np.nonzero(valid)
    if len(xx) < 500:
        raise RuntimeError("有效深度点太少，无法拟合传送带平面")
    z = depth_m[yy, xx].astype(float)
    camera_points = np.column_stack(((xx - K[0, 2]) * z / K[0, 0],
                                     (yy - K[1, 2]) * z / K[1, 1], z))

    # RANSAC dominant plane. Subsample for bounded runtime and use a fixed seed
    # so a repeated still frame produces a reproducible overlay.
    rng = np.random.default_rng(20261210)
    sample_ids = rng.choice(len(camera_points), min(12000, len(camera_points)), replace=False)
    cloud = camera_points[sample_ids]
    best_inliers = None
    best_count = 0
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
        if count > best_count:
            best_count, best_inliers = count, inliers
    if best_inliers is None or best_count < max(250, int(.08 * len(cloud))):
        raise RuntimeError("未能从 RGB-D 中可靠找到传送带/桌面主平面；检查深度质量和视角")

    # Least-squares refine the consensus plane.
    plane_pts = cloud[best_inliers]
    plane_center = plane_pts.mean(axis=0)
    _, _, vh = np.linalg.svd(plane_pts - plane_center, full_matrices=False)
    normal = vh[-1]
    if normal[2] > 0:
        normal = -normal  # positive signed residual points from belt toward camera
    offset = -float(normal @ plane_center)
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
    return points, {"segmentation": "dominant RGB-D plane removal + pale connected protrusion",
                    "component_bbox_xywh": bbox, "depth_points": int(len(points)),
                    "plane_inliers": best_count, "plane_normal_camera": normal.tolist(),
                    "plane_protrusion_range_m": [.007, .22],
                    "provided_support_z_m": support_z,
                    "belt_bounds_base_m": belt_bounds,
                    "belt_roi_xyxy_px": belt_roi_px}


def get_rgbd_observation(args, T_base_camera, *, belt_roi_px=None, expected_image_size=None):
    import cv2

    rgb, depth, K, meta = capture_rgbd(args)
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
    print(f"[detect] automatic segmentation (candidate only): {detection}; starting CAD fit", flush=True)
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


def show_palm_pose(T_base_camera, T_base_palm, candidate_id, pipe_bbox, cad_bbox, camera_name, camera_frame, timeout):
    """Show live synchronized RGB-D with the selected palm frame projected into RGB."""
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
    image_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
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
    print("[preview] 等待实时 RGB-D；白点是 palm 原点，RGB 三轴表示 palm 姿态；按 q/Esc 关闭。", flush=True)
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
                    cv2.putText(annotated, "CAD-fit object extent", (cx, min(annotated.shape[0] - 5, cy + 20)),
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
                depth_vis = np.clip(depth_m / 2.0 * 255, 0, 255).astype(np.uint8)
                depth_vis[~np.isfinite(depth_m) | (depth_m <= 0)] = 0
                depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_TURBO)
                cv2.imshow(title, np.hstack((annotated, depth_vis)))
                shown = True
            if shown and (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                break
            if not shown and time.monotonic() >= deadline:
                raise TimeoutError(f"No live RGB-D pairs received within {timeout:g}s")
    finally:
        cv2.destroyAllWindows()
        executor.remove_node(node)
        executor.shutdown()
        node.destroy_node()
        context.try_shutdown()

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--camera-name", default="gemini")
    p.add_argument("--camera-frame", default="gemini_color_optical_frame")
    p.add_argument("--camera-timeout", type=float, default=10.)
    p.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    p.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    p.add_argument("--object", type=Path, default=DEFAULT_OBJECT)
    p.add_argument("--support-z", type=float, default=None,
                   help="Optional table height in A7 base frame, meters; normally inferred from the RGB-D plane")
    p.add_argument("--belt-bounds", nargs=4, type=float, metavar=("X_MIN", "X_MAX", "Y_MIN", "Y_MAX"),
                   help="Optional conveyor bounds in A7 base frame, meters")
    p.add_argument("--can", default="can1")
    p.add_argument("--side", choices=("left", "right"), default="left")
    p.add_argument("--tcp", nargs=3, type=float, default=[0., 0., 0.], metavar=("DX", "DY", "DZ"),
                   help="Additional SDK TCP translation from the last A7 URDF link (m); library palm mount transform is applied automatically")
    p.add_argument("--pregrasp-distance", type=float, default=.08)
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--candidate-limit", type=int, default=40)
    p.add_argument("--max-fit-rms-mm", type=float, default=3.5,
                   help="Maximum CAD surface-fit RMS; fits above 3.5 mm are diagnostic only")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if (args.top <= 0 or args.candidate_limit <= 0 or args.camera_timeout <= 0
            or args.pregrasp_distance <= 0 or args.max_fit_rms_mm <= 0):
        raise SystemExit("top, candidate-limit, timeout and pregrasp-distance must be positive")
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    camera_meta = calibration.get("camera", {})
    if camera_meta.get("frame_id") != args.camera_frame:
        raise RuntimeError(f"Calibration camera frame {camera_meta.get('frame_id')!r} differs from {args.camera_frame!r}")
    T_base_camera = load_transform(args.calibration, "T_base_camera")
    library = json.loads(args.library.read_text(encoding="utf-8"))
    object_data = json.loads(args.object.read_text(encoding="utf-8"))
    if library.get("hand_side") != args.side:
        raise RuntimeError(f"Grasp library hand_side={library.get('hand_side')!r}, requested {args.side!r}")
    if library.get("object_id") != object_data.get("object_id"):
        raise RuntimeError("Grasp library and object geometry IDs differ")
    if library["frames"].get("palm_frame") != "lh_hand_base_link (wrist_mount origin)":
        raise RuntimeError("Unexpected palm frame in grasp library")

    print("[SAFETY] Read-only: no arm enable/move or hand command is sent.", flush=True)
    print(f"[CAD] fitting {library['object_id']} from {ROOT / 'guiji/dn110mm-U009_body.xml'}", flush=True)
    print("[calibration] residuals:", calibration.get("residuals", {}), flush=True)
    print("[warning] external calibration independently validated:", calibration.get("independent_validation_passed", False), flush=True)
    print("[warning] IK reachability is not path collision checking; do not execute this output as a motion command.", flush=True)

    sys.path.insert(0, str(ROOT / "conveyor_grasp_bundle/scripts"))
    from conveyor_dn110 import fit_elbow, geometry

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
        candidates = sorted(library["candidates"], key=lambda c: (
            c["candidate_id"] not in recommended,
            not c.get("yaw_validation", {}).get("all_passed", False),
            -int(c.get("yaw_validation", {}).get("passed", 0)),
            -float(c.get("lift_test", {}).get("min_hold_lift_m", 0.0)),
        ))[:args.candidate_limit]
        ranked = []
        for candidate, T_base_palm, outward in library_poses(T_base_object, {**library, "candidates": candidates}, object_data):
            pre = T_base_palm.copy()
            pre[:3, 3] += args.pregrasp_distance * outward
            pre_tcp = palm_to_sdk_tcp_pose(pre, args.side, args.tcp)
            grasp_tcp = palm_to_sdk_tcp_pose(T_base_palm, args.side, args.tcp)
            pre_ik = goto._solve_ik(arm, Pose.from_list(pose_matrix_to_zyx(pre_tcp)), current_angles, current_angles, limits)
            if pre_ik is None:
                continue
            dpre, pre_q, pre_pos_err, pre_rot_err, _ = pre_ik
            grasp_ik = goto._solve_ik(arm, Pose.from_list(pose_matrix_to_zyx(grasp_tcp)), pre_q, pre_q, limits)
            if grasp_ik is None:
                continue
            dgrasp, _, grasp_pos_err, grasp_rot_err, _ = grasp_ik
            ranked.append((dpre + .35*dgrasp, candidate, pre, T_base_palm, dpre, dgrasp,
                           pre_pos_err, pre_rot_err, grasp_pos_err, grasp_rot_err))
        ranked.sort(key=lambda x: x[0])
        if not ranked:
            print("[plan] no palm-library candidate passed sequential pregrasp/grasp IK", file=sys.stderr)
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
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit("Interrupted")
    except Exception as exc:
        print(f"[plan] ERROR: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1)
