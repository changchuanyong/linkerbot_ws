#!/usr/bin/env python3
"""Automatically calibrate a fixed head camera to the A7 robot base.

A rigid target is attached to the robot hand/palm. The arm moves through a
small set of poses while the fixed camera observes the tag. The script records
robot FK poses and camera PnP poses, then solves for both T_base_camera and the
unknown fixed T_ee_tag using OpenCV robot-world/hand-eye calibration.

Important:
- Keep the robot head at the same fixed angle throughout calibration/use.
- Attach the tag to a rigid, non-moving part of the hand.
- Measure --tag-size as the side length of the printed black tag square.
- Optional --initial-pose prepositions slowly; no automatic camera visibility search.
- The script uses small offsets around the initial TCP pose; clear the workspace.
"""

from __future__ import annotations

import argparse
from itertools import combinations
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace

# Direct invocation also needs the shared tools (runlog, SDK and camera).
TOOLS = str(Path(__file__).resolve().parents[1])
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import numpy as np

import runlog
from calibration import DATA_DIR

# Reuse the exact motion/pose helpers and the camera transport implementation
# already present in this workspace.
import goto_pose as goto
import camera_view
from calibration import charuco_board
from calibration import calibration_stillness as stillness


INITIAL_JOINT_CONVERGENCE_TOL = 0.003  # rad; final TCP FK tolerance is checked separately


# ---------------------------------------------------------------------------
# Rigid-transform helpers. Convention: T_A_B maps coordinates in B into A.
# ---------------------------------------------------------------------------

def pose_to_matrix(pose) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(
        goto._zyx_matrix(float(pose.rx), float(pose.ry), float(pose.rz)),
        dtype=np.float64,
    )
    T[:3, 3] = [float(pose.x), float(pose.y), float(pose.z)]
    return T


def invert_transform(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64)
    R = T[:3, :3]
    t = T[:3, 3]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def rotation_error_rad(R1: np.ndarray, R2: np.ndarray) -> float:
    R = R1 @ R2.T
    cosine = max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0))
    return math.acos(cosine)


def transform_error(T1: np.ndarray, T2: np.ndarray) -> tuple[float, float]:
    delta = invert_transform(T1) @ T2
    return float(np.linalg.norm(delta[:3, 3])), rotation_error_rad(
        delta[:3, :3], np.eye(3)
    )


def pose_values(pose):
    return [
        float(pose.x), float(pose.y), float(pose.z),
        float(pose.rx), float(pose.ry), float(pose.rz),
    ]


def generate_waypoints(Pose, current_pose, translation_step: float,
                       rotation_step_deg: float):
    """Small, symmetric offsets around the current pose in URDF-base coordinates.

    Euler angles follow goto_pose.py's extrinsic ZYX convention. The current
    pose itself is captured separately, so this returns only motion targets.
    """
    d = float(translation_step)
    a = math.radians(float(rotation_step_deg))
    offsets = [
        ("x+",  d, 0, 0, 0, 0, 0),
        ("x-", -d, 0, 0, 0, 0, 0),
        ("y+", 0,  d, 0, 0, 0, 0),
        ("y-", 0, -d, 0, 0, 0, 0),
        ("z+", 0, 0,  d, 0, 0, 0),
        ("z-", 0, 0, -d, 0, 0, 0),
        ("rx+", 0, 0, 0,  a, 0, 0),
        ("rx-", 0, 0, 0, -a, 0, 0),
        ("ry+", 0, 0, 0, 0,  a, 0),
        ("ry-", 0, 0, 0, 0, -a, 0),
        ("rz+", 0, 0, 0, 0, 0,  a),
        ("rz-", 0, 0, 0, 0, 0, -a),
        ("rx+_ry+", 0, 0, 0,  a,  a, 0),
        ("rx-_rz+", 0, 0, 0, -a, 0,  a),
        ("ry-_rz-", 0, 0, 0, 0, -a, -a),
    ]
    base = pose_values(current_pose)
    targets = []
    for label, dx, dy, dz, drx, dry, drz in offsets:
        values = [
            base[0] + dx, base[1] + dy, base[2] + dz,
            base[3] + drx, base[4] + dry, base[5] + drz,
        ]
        targets.append((label, Pose.from_list(values)))
    return targets


# ---------------------------------------------------------------------------
# Orbbec camera reader. Uses the same ROS topics, pairing, driver launch,
# serial verification and RGB decoder as camera_view.py.
# ---------------------------------------------------------------------------

class OrbbecCamera:
    def __init__(self, args):
        try:
            import cv2  # noqa: F401
            import rclpy
            from rclpy.context import Context
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.qos import QoSProfile, ReliabilityPolicy
            from sensor_msgs.msg import CameraInfo, Image
            from orbbec_camera_msgs.srv import GetDeviceInfo
        except ImportError as exc:
            raise RuntimeError(
                "无法导入 ROS 2 / Orbbec Python 依赖。请先 source ROS 2 与 Orbbec 环境，"
                "并使用 linkerbot-arm-jazzy venv。"
            ) from exc

        self.args = args
        self.rclpy = rclpy
        self.driver_process = None
        self.context = Context()
        self.node = None
        self.executor = None
        self.buffer = camera_view.RGBDPairBuffer()
        self.closed = False

        rclpy.init(context=self.context)
        try:
            if not args.no_launch_driver:
                launch_args = SimpleNamespace(
                    camera_name=args.camera_name,
                    serial=args.serial,
                    width=args.width,
                    height=args.height,
                    fps=args.fps,
                )
                self.driver_process = camera_view._launch_driver(launch_args)

            self.node = rclpy.create_node(
                "linkerbot_eye_to_hand_calibration_camera", context=self.context
            )
            self.executor = SingleThreadedExecutor(context=self.context)
            self.executor.add_node(self.node)
            namespace = "/" + args.camera_name.strip("/")

            client = self.node.create_client(
                GetDeviceInfo, namespace + "/get_device_info"
            )
            print(f"[camera] waiting for {namespace}/get_device_info", flush=True)
            deadline = time.monotonic() + 45.0
            while not client.wait_for_service(timeout_sec=0.5):
                if self.driver_process is not None and self.driver_process.poll() is not None:
                    raise RuntimeError(
                        f"Orbbec driver exited with code {self.driver_process.returncode}"
                    )
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        "等待 Orbbec get_device_info 超时；检查相机序列号、驱动和 ROS 环境。"
                    )
            future = client.call_async(GetDeviceInfo.Request())
            self.executor.spin_until_future_complete(future, timeout_sec=5.0)
            response = future.result() if future.done() else None
            if response is None or not response.success:
                raise RuntimeError("无法通过 Orbbec get_device_info 验证相机")
            self.device = response.info
            if self.device.serial_number != args.serial:
                raise RuntimeError(
                    f"相机序列号不匹配：实际 {self.device.serial_number!r}，"
                    f"请求 {args.serial!r}"
                )
            print(
                f"[camera] connected: {self.device.name}, serial={self.device.serial_number}",
                flush=True,
            )

            image_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
            info_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
            for kind in ("color", "depth"):
                topic = f"{namespace}/{kind}"
                self.node.create_subscription(
                    Image,
                    topic + "/image_raw",
                    lambda msg, key=kind: self.buffer.push_image(key, msg),
                    image_qos,
                )
                self.node.create_subscription(
                    CameraInfo,
                    topic + "/camera_info",
                    lambda msg, key=kind: self.buffer.push_info(key, msg),
                    info_qos,
                )
                print(f"[camera] subscribed: {topic}/image_raw and camera_info")
        except Exception:
            self.close()
            raise

    def next_frame(self, timeout: float):
        import cv2  # noqa: F401

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.driver_process is not None and self.driver_process.poll() is not None:
                raise RuntimeError(
                    f"Orbbec driver exited with code {self.driver_process.returncode}"
                )
            self.executor.spin_once(timeout_sec=0.05)
            pair = self.buffer.pop()
            if pair is None:
                continue
            color_msg, depth_msg, color_info, depth_info = pair
            color_size = (color_msg.width, color_msg.height)
            depth_size = (depth_msg.width, depth_msg.height)
            if (
                color_size != depth_size
                or color_size != (color_info.width, color_info.height)
                or color_size != (depth_info.width, depth_info.height)
                or color_msg.header.frame_id != depth_msg.header.frame_id
                or color_msg.header.frame_id != color_info.header.frame_id
                or color_msg.header.frame_id != depth_info.header.frame_id
            ):
                raise RuntimeError(
                    "RGB、registered depth 和 CameraInfo 的尺寸或 frame_id 不一致："
                    f"color={color_size}/{color_msg.header.frame_id}, "
                    f"depth={depth_size}/{depth_msg.header.frame_id}"
                )
            K = np.asarray(color_info.k, dtype=np.float64).reshape(3, 3)
            D = np.asarray(color_info.d, dtype=np.float64).reshape(-1, 1)
            if not color_msg.header.frame_id.endswith("_color_optical_frame"):
                raise RuntimeError(
                    "RGB 图像不是 color optical frame；不能把非 optical frame 的 PnP 位姿 "
                    "直接当作相机光学坐标系使用。实际 frame_id="
                    f"{color_msg.header.frame_id!r}"
                )
            if not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
                raise RuntimeError("CameraInfo 中的 RGB 相机内参无效")
            if not np.allclose(K.ravel(), np.asarray(depth_info.k, dtype=np.float64)):
                raise RuntimeError("RGB 与 registered depth 的内参不一致")
            if not np.isfinite(D).all() or (np.any(D) and (
                color_info.distortion_model not in ("plumb_bob", "rational_polynomial")
                or D.size not in (4, 5, 8)
            )):
                raise RuntimeError(
                    f"不支持当前 Orbbec RGB 畸变参数：model={color_info.distortion_model!r}, "
                    f"D.size={D.size}"
                )
            rgb = camera_view._decode_rgb(color_msg)
            depth_m = camera_view._decode_depth_m(depth_msg)
            stamp_ms = camera_view._stamp_ns(color_msg) / 1_000_000.0
            metadata = {
                "serial": self.device.serial_number,
                "camera_name": self.device.name,
                "camera_namespace": "/" + self.args.camera_name.strip("/"),
                "frame_id": color_msg.header.frame_id,
                "timestamp_ms": stamp_ms,
                "rgb_resolution": list(color_size),
                "K": K.tolist(),
                "D": D.reshape(-1).tolist(),
                "distortion_model": color_info.distortion_model,
                "rgb_depth_delta_ms": abs(
                    camera_view._stamp_ns(color_msg) - camera_view._stamp_ns(depth_msg)
                ) / 1_000_000.0,
            }
            return rgb, depth_m, K, D, metadata
        raise TimeoutError("等待同步 RGB-D 帧超时")

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.executor is not None:
            try:
                self.executor.shutdown()
            except Exception:
                pass
        if self.node is not None:
            try:
                self.node.destroy_node()
            except Exception:
                pass
        try:
            self.context.try_shutdown()
        except Exception:
            pass
        camera_view._stop_process(self.driver_process)


# ---------------------------------------------------------------------------
# Calibration target detection and PnP.
# ---------------------------------------------------------------------------

def make_apriltag_detector(cv2):
    if not hasattr(cv2, "aruco"):
        raise RuntimeError(
            "当前 OpenCV 没有 cv2.aruco。请在当前 venv 安装 opencv-contrib-python，"
            "并确认没有同时安装冲突的 opencv-python。"
        )
    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_APRILTAG_36h11)
    if hasattr(aruco, "ArucoDetector"):
        if hasattr(aruco, "DetectorParameters"):
            parameters = aruco.DetectorParameters()
        else:
            parameters = aruco.DetectorParameters_create()
        detector = aruco.ArucoDetector(dictionary, parameters)
        return lambda gray: detector.detectMarkers(gray)

    # OpenCV 4.6 legacy Python bindings in the arm venv segfault when a
    # DetectorParameters object is passed to detectMarkers (even on a blank
    # uint8 image). Its built-in defaults work; do not pass the object here.
    return lambda gray: aruco.detectMarkers(gray, dictionary)


def detect_apriltag_pose_candidates(cv2, detect_fn, rgb, K, D, tag_size, wanted_id,
                                    max_reprojection_error):
    """Return all valid IPPE pose candidates, ordered by reprojection error."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    corners_list, ids, _rejected = detect_fn(gray)
    if ids is None or len(ids) == 0:
        return []

    half = float(tag_size) / 2.0
    # Required corner order for SOLVEPNP_IPPE_SQUARE:
    # top-left, top-right, bottom-right, bottom-left in the tag frame.
    object_points = np.asarray(
        [
            [-half, +half, 0.0],
            [+half, +half, 0.0],
            [+half, -half, 0.0],
            [-half, -half, 0.0],
        ],
        dtype=np.float64,
    )

    candidates = []
    for corners, marker_id in zip(corners_list, ids.reshape(-1)):
        marker_id = int(marker_id)
        if wanted_id is not None and marker_id != wanted_id:
            continue
        image_points = np.asarray(corners, dtype=np.float64).reshape(4, 2)
        candidates.extend(planar_candidates(
            cv2, object_points, image_points, K, D, cv2.SOLVEPNP_IPPE_SQUARE,
            marker_id, max_reprojection_error,
        ))
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates


def planar_candidates(cv2, object_points, image_points, K, D, flag, marker_id,
                      max_reprojection_error):
    candidates = []
    hull = cv2.convexHull(image_points.astype(np.float32))
    area = abs(float(cv2.contourArea(hull)))
    try:
        result = cv2.solvePnPGeneric(
            object_points,
            image_points,
            K,
            D if D.size else None,
            flags=flag,
        )
    except cv2.error:
        return []
    if not result[0]:
        return []
    rvecs, tvecs = result[1], result[2]
    for rvec, tvec in zip(rvecs, tvecs):
        tvec = np.asarray(tvec, dtype=np.float64).reshape(3)
        if tvec[2] <= 0:
            continue
        rvec = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
        if hasattr(cv2, "solvePnPRefineLM"):
            try:
                rvec, tvec_refined = cv2.solvePnPRefineLM(
                    object_points,
                    image_points,
                    K,
                    D if D.size else None,
                    rvec,
                    tvec.reshape(3, 1),
                )
                tvec = np.asarray(tvec_refined, dtype=np.float64).reshape(3)
            except cv2.error:
                pass
        projected, _ = cv2.projectPoints(
            object_points, rvec, tvec.reshape(3, 1), K, D if D.size else None
        )
        reprojection_error = float(
            np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - image_points) ** 2, axis=1)))
        )
        if (not np.isfinite(reprojection_error) or reprojection_error > max_reprojection_error
                or not np.isfinite(tvec).all() or tvec[2] <= 0):
            continue
        R, _ = cv2.Rodrigues(rvec)
        T_camera_tag = np.eye(4, dtype=np.float64)
        T_camera_tag[:3, :3] = R
        T_camera_tag[:3, 3] = tvec
        candidates.append(
            (reprojection_error, -area, marker_id, T_camera_tag, image_points)
        )
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates


def select_apriltag_pose_candidate(candidates, ambiguity_gap_px=0.08,
                                   ambiguity_rotation_deg=8.0):
    """Choose the best PnP candidate, rejecting near-tied, distinct poses.

    A planar square can have two very different rotations with nearly identical
    pixel reprojection error. Reject those observations instead of silently
    allowing a frame-to-frame pose flip into hand-eye calibration.
    """
    if not candidates:
        return None, None
    best = candidates[0]
    if len(candidates) > 1:
        second = candidates[1]
        gap = abs(float(second[0]) - float(best[0]))
        R0, R1 = best[3][:3, :3], second[3][:3, :3]
        angle_deg = math.degrees(rotation_error_rad(R0, R1))
        translation_m = float(np.linalg.norm(best[3][:3, 3] - second[3][:3, 3]))
        if gap <= ambiguity_gap_px and angle_deg >= ambiguity_rotation_deg:
            return None, (
                f"Planar pose ambiguous: Δreproj={gap:.3f}px, "
                f"Δrot={angle_deg:.1f}deg, Δt={translation_m*1000:.1f}mm; "
                "tilt/bring target closer or improve focus"
            )
    err, _neg_area, marker_id, T, points = best
    return (marker_id, T, err, points), None


def detect_apriltag_pose(cv2, detect_fn, rgb, K, D, tag_size, wanted_id,
                         max_reprojection_error):
    candidates = detect_apriltag_pose_candidates(
        cv2, detect_fn, rgb, K, D, tag_size, wanted_id, max_reprojection_error
    )
    # Preserve existing motion-calibration behavior; the manual workflow uses
    # the ambiguity-aware selector explicitly and displays rejected frames.
    if not candidates:
        return None
    err, _neg_area, marker_id, T, points = candidates[0]
    return marker_id, T, err, points


def make_target_detector(cv2, args):
    if args.target == "charuco":
        return charuco_board.make_detector(cv2, args.square_mm)
    return make_apriltag_detector(cv2)


def detect_target(cv2, detect_fn, rgb, K, D, args, wanted_id, *, manual=False,
                  observation=None):
    if args.target == "charuco":
        corners, ids = detect_fn(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        pairs = charuco_board.correspondences(corners, ids, args.square_mm)
        if pairs is None:
            count = 0 if ids is None else len(ids)
            return None, f"ChArUco: {count} corners; need {charuco_board.MIN_CORNERS}+ across 3 rows/cols"
        candidates = planar_candidates(cv2, *pairs, K, D, cv2.SOLVEPNP_IPPE,
                                       "ChArUco", args.max_reprojection_error)
        if not candidates:
            return None, "ChArUco: pose or reprojection rejected"
    elif manual:
        candidates = detect_apriltag_pose_candidates(
            cv2, detect_fn, rgb, K, D, args.tag_size, wanted_id, args.max_reprojection_error)
    else:
        return detect_apriltag_pose(
            cv2, detect_fn, rgb, K, D, args.tag_size, wanted_id, args.max_reprojection_error), None
    detection, status = select_apriltag_pose_candidate(
        candidates, getattr(args, "ambiguity_gap_px", 0.08),
        getattr(args, "ambiguity_rotation_deg", 8.0))
    if detection is not None and args.target == "charuco" and observation is not None:
        observation.update(ids=np.asarray(ids).ravel().tolist(), pixels=pairs[1].tolist(),
                           K=K.tolist(), D=D.ravel().tolist(), square_mm=args.square_mm)
    return detection, status


def average_transforms(transforms):
    translations = np.stack([T[:3, 3] for T in transforms], axis=0)
    rotations = np.stack([T[:3, :3] for T in transforms], axis=0)
    Rsum = rotations.sum(axis=0)
    U, _S, Vt = np.linalg.svd(Rsum)
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(U @ Vt)
    Rmean = U @ correction @ Vt
    Tmean = np.eye(4, dtype=np.float64)
    Tmean[:3, :3] = Rmean
    Tmean[:3, 3] = np.median(translations, axis=0)
    return Tmean


def draw_detection(cv2, rgb, detection, pose_label, collected, required,
                   detection_enabled=True, detection_status=None):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if detection is not None:
        tag_id, _T, error, points = detection
        if tag_id == "ChArUco":
            for point in np.rint(points).astype(np.int32):
                cv2.circle(bgr, tuple(point), 3, (0, 255, 0), 1)
            text = f"ChArUco {len(points)} corners reproj={error:.2f}px"
        else:
            cv2.polylines(bgr, [points.astype(np.int32)], True, (0, 255, 0), 2)
            center = tuple(np.round(points.mean(axis=0)).astype(int))
            cv2.circle(bgr, center, 4, (0, 0, 255), -1)
            text = f"ID={tag_id} reproj={error:.2f}px"
        cv2.putText(bgr, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (0, 255, 0), 2, cv2.LINE_AA)
    else:
        text = detection_status or (
            "Target not detected" if detection_enabled else "RGB (tag detection OFF)"
        )
        cv2.putText(bgr, text, (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2, cv2.LINE_AA)
    status = f"{pose_label}: {collected}/{required}" if detection_enabled else pose_label
    cv2.putText(bgr, status, (12, 56),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA)
    return bgr


def preprocess_rgb(cv2, rgb, denoise=True):
    """Apply a mild spatial low-pass filter without buffering frames."""
    if not denoise:
        return rgb
    return cv2.GaussianBlur(rgb, (3, 3), sigmaX=0.65)


def draw_rgbd_preview(cv2, rgb, depth_m, detection, pose_label, collected, required,
                      detection_enabled=True, detection_status=None):
    """Render RGB and registered metric depth side by side."""
    rgb_panel = draw_detection(
        cv2, rgb, detection, pose_label, collected, required, detection_enabled,
        detection_status,
    )

    # Keep a fixed 0-2 m scale so depth colors are comparable between frames.
    depth_m = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(depth_m) & (depth_m > 0.0)
    depth_u8 = np.zeros(depth_m.shape, dtype=np.uint8)
    depth_u8[valid] = np.clip(depth_m[valid] * (255.0 / 2.0), 0, 255).astype(np.uint8)
    depth_panel = cv2.applyColorMap(depth_u8, cv2.COLORMAP_TURBO)
    depth_panel[~valid] = 0
    cv2.putText(depth_panel, "Registered depth (0-2 m)", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(depth_panel, f"valid: {100.0 * valid.mean():.1f}%", (12, 56),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return np.hstack((rgb_panel, depth_panel))


def run_preview_only(args, cv2, camera=None):
    """Preview RGB-D without robot access, optionally overlay ChArUco corners."""
    detector = make_target_detector(cv2, args) if args.target == "charuco" and args.preview_only else None
    owns_camera = camera is None
    if owns_camera:
        camera = OrbbecCamera(args)
    frame_index = 0
    try:
        print("[preview-only] 显示 RGB 与对齐深度；按 q 或 Esc 退出。", flush=True)
        while True:
            rgb, depth_m, K, D, _metadata = camera.next_frame(timeout=args.capture_timeout)
            processed_rgb = preprocess_rgb(cv2, rgb, denoise=not args.no_rgb_denoise)
            frame_index += 1
            detection, status = (None, None)
            if detector is not None:
                detection, status = detect_target(cv2, detector, processed_rgb, K, D, args, None)
            preview = draw_rgbd_preview(
                cv2, processed_rgb, depth_m, detection, f"frame {frame_index} | q / Esc: quit", 0, 0,
                detection_enabled=False, detection_status=status,
            )
            cv2.imshow("Eye-to-Hand Calibration | RGB + Registered Depth", preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        try:
            if owns_camera:
                camera.close()
        finally:
            cv2.destroyAllWindows()
    return 0


def wait_for_tag_retry_or_disable(camera, cv2, args, pose_label):
    """Keep the enabled arm holding while the operator fixes/retries the tag.

    Press r in the RGB-D window to retry detection. To intentionally release
    motor torque and exit, press q/Esc and type DISABLE in the terminal.
    """
    print(
        "\n[tag] 当前姿态未识别到标定板。机械臂保持使能并停在当前位置；"
        "请不要断开进程或 CAN。调整标定板 后按预览窗口 r 重试。",
        flush=True,
    )
    print("[tag] 如确需解除电机保持：按 q/Esc，再在终端输入 DISABLE。", flush=True)
    while True:
        try:
            rgb, depth_m, _K, _D, _metadata = camera.next_frame(
                timeout=min(args.capture_timeout, 1.0)
            )
            processed_rgb = preprocess_rgb(cv2, rgb, denoise=not args.no_rgb_denoise)
            preview = draw_rgbd_preview(
                cv2, processed_rgb, depth_m, None,
                f"{pose_label} | HOLD | r: retry, q: release",
                0, args.frames_per_pose,
                detection_status="Target not detected; arm holding",
            )
            cv2.imshow("Eye-to-Hand Calibration | RGB + Registered Depth", preview)
            key = cv2.waitKey(1) & 0xFF
        except TimeoutError:
            # Keep polling the window so the operator can still explicitly
            # release the hold even if the camera stream temporarily stalls.
            try:
                key = cv2.waitKey(100) & 0xFF
            except Exception:
                key = -1
        except KeyboardInterrupt:
            print("\n仍保持当前位置；按 r 重试，或按 q 后输入 DISABLE 退出。", flush=True)
            continue
        except Exception as exc:
            print(f"[tag] RGB-D 预览暂时失败，机械臂仍保持使能：{exc}", flush=True)
            try:
                answer = input("输入 RETRY 重连预览，或输入 DISABLE 解除保持退出：").strip()
            except KeyboardInterrupt:
                continue
            if answer == "DISABLE":
                return False
            continue

        if key == ord("r"):
            return True
        if key in (ord("q"), 27):
            try:
                answer = input(
                    "机械臂正在保持当前位置。输入 DISABLE 才解除保持并退出（其他输入继续保持）："
                ).strip()
            except KeyboardInterrupt:
                print("\n仍保持当前位置；按 r 重试，或按 q 后输入 DISABLE 退出。", flush=True)
                continue
            if answer == "DISABLE":
                return False
            print("继续保持当前位置。", flush=True)


def capture_tag_pose(camera, cv2, detect_fn, args, pose_label, expected_id,
                     sample_index, arm=None):
    window = stillness.Window(args)
    transforms, errors = [], []
    frames = []
    last_rgb = None
    last_metadata = None
    deadline = time.monotonic() + args.capture_timeout
    chosen_id = expected_id
    preview_started = False
    def complete():
        return len(transforms) >= args.frames_per_pose and (arm is None or window.elapsed >= args.stable_seconds)

    while time.monotonic() < deadline and not complete():
        remaining = max(0.2, deadline - time.monotonic())
        try:
            rgb, depth_m, K, D, metadata = camera.next_frame(min(1.5, remaining))
        except TimeoutError:
            window.clear()
            transforms.clear(); errors.clear(); frames.clear()
            continue
        if arm is not None:
            fb = arm.get_feedback()
            if not fb.is_fresh(args.max_feedback_age):
                window.clear()
                transforms.clear(); errors.clear(); frames.clear()
                continue
            q = np.array([joint.angle for joint in fb.joints], dtype=float)
            fk = pose_to_matrix(arm.forward_kinematics(q))
            reset = window.push(time.monotonic(), q, fk)
            if reset:
                print(f"[stillness] reset: {reset}", flush=True)
                transforms.clear(); errors.clear(); frames.clear()
        processed_rgb = preprocess_rgb(cv2, rgb, denoise=not args.no_rgb_denoise)
        if not args.no_preview and not preview_started:
            # Flush a live RGB-D frame to the GUI before entering native OpenCV
            # AprilTag code, so the user can see the camera even if it crashes.
            pending = draw_rgbd_preview(
                cv2, processed_rgb, depth_m, None, pose_label,
                len(transforms), args.frames_per_pose,
                detection_status="Target: detecting...",
            )
            cv2.imshow("Eye-to-Hand Calibration | RGB + Registered Depth", pending)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                raise KeyboardInterrupt("用户退出标定")
            preview_started = True

        observation = {}
        detection, status = detect_target(
            cv2, detect_fn, processed_rgb, K, D, args, chosen_id, observation=observation)
        if detection is not None:
            marker_id, T_camera_tag, reproj, _points = detection
            if chosen_id is None:
                chosen_id = marker_id
                print(f"[tag] selected target={chosen_id}", flush=True)
            if marker_id == chosen_id:
                if observation:
                    frames.append(dict(observation, timestamp_ms=metadata.get("timestamp_ms")))
                transforms.append(T_camera_tag)
                errors.append(reproj)
                last_rgb = rgb
                last_metadata = metadata
        if not args.no_preview:
            preview = draw_rgbd_preview(
                cv2, processed_rgb, depth_m, detection, pose_label,
                len(transforms), args.frames_per_pose, detection_status=status,
            )
            cv2.imshow("Eye-to-Hand Calibration | RGB + Registered Depth", preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                raise KeyboardInterrupt("用户退出标定")
    if not complete():
        print(
            f"[capture] {pose_label}: 只获得 {len(transforms)}/{args.frames_per_pose} 帧有效标定板图像，跳过该姿态",
            flush=True,
        )
        return None, chosen_id
    return {
        **({"stillness": window.stats()} if arm is not None else {}),
        **({"charuco_frames": frames} if frames else {}),
        "T_camera_tag": average_transforms(transforms),
        "reprojection_error_px_median": float(np.median(errors)),
        "reprojection_error_px_mean": float(np.mean(errors)),
        "frames_used": len(transforms),
        "rgb": last_rgb,
        "camera_metadata": last_metadata,
        "tag_id": chosen_id,
    }, chosen_id


# ---------------------------------------------------------------------------
# OpenCV robot-world/hand-eye solver.
# ---------------------------------------------------------------------------

def solve_eye_to_hand(cv2, samples, *, weighting="raw", verbose=True):
    """Refine every finite OpenCV seed independently on the same observations."""
    seeds = _opencv_candidates(cv2, samples)
    comparison = [{"method": method, **m} for _, method, _, _, m in seeds]
    _, name, X, Y, metrics = seeds[0]
    if not any("charuco_frames" in sample for sample in samples):
        return X, Y, name, metrics, comparison

    attempts, valid = [], []
    for _, method, x0, y0, baseline in seeds:
        trial = dict(accepted=False, initial_solver=method, initial_T_base_camera=x0.tolist(),
                     initial_T_ee_tag=y0.tolist(), weighting=weighting)
        attempts.append(trial)
        try:
            from calibration.charuco_refinement import refine
            x, y = refine(cv2, samples, x0, y0, trial, weighting)
            m = calibration_residuals(samples, x, y)
            for key, limit in (("translation_rms_m", .02), ("rotation_rms_rad", math.radians(5))):
                if not math.isfinite(m[key]) or m[key] > max(limit, baseline[key]):
                    raise ValueError(f"closure {key} exceeds warning limit and got worse")
            trial.update(accepted=True, T_base_camera=x.tolist(), T_ee_tag=y.tolist())
            comparison.append({"method": method + "+GLOBAL_REPROJECTION", **m})
            valid.append((trial, x, y, m))
        except (ImportError, ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError, cv2.error) as exc:
            trial["reason"] = str(exc)
    if valid:
        selected, X, Y, metrics = min(valid, key=lambda entry: (
            entry[0]["candidate_cost"], entry[0]["candidate_rms_px"], entry[0]["initial_solver"]))
        name = selected["initial_solver"] + "+GLOBAL_REPROJECTION"
        if verbose:
            print(f"[global] {name} {weighting} {selected['poses']} poses, "
                  f"{selected['frames']} frames, {selected['corners']} corners | RMS "
                  f"{selected['initial_rms_px']:.4f} -> {selected['candidate_rms_px']:.4f} px, "
                  f"normalized condition {selected['normalized_condition']:.2f}", flush=True)
    else:
        selected = attempts[0]
        if verbose:
            print(f"[global] 保留 {name} 初值，未采用优化结果。原因 {selected['reason']}", file=sys.stderr)
    metrics["global_reprojection"] = dict(selected, attempts=attempts)
    return X, Y, name, metrics, comparison


def solve_opencv(cv2, samples):
    seeds = _opencv_candidates(cv2, samples)
    _, name, X, Y, metrics = seeds[0]
    return X, Y, name, metrics, [{"method": method, **m} for _, method, _, _, m in seeds]


def _opencv_candidates(cv2, samples):
    """Solve T_base_camera and T_ee_tag from A_i Y = X B_i.

    A_i = T_base_ee, B_i = T_camera_tag,
    X = T_base_camera, Y = T_ee_tag.

    OpenCV calibrateRobotWorldHandEye expects T_world_camera and
    T_base_gripper. We pass inv(T_camera_tag)=T_tag_camera as world-to-camera,
    and inv(T_base_ee)=T_ee_base as base-to-gripper, with the frame mapping:
    world=camera, camera=tag, base=robot base, gripper=EE.
    It returns T_camera_base and T_tag_ee; invert both for X and Y.
    """
    if len(samples) < 3:
        raise RuntimeError("OpenCV robot-world/hand-eye 至少需要 3 组数据")

    R_world2cam, t_world2cam = [], []
    R_base2gripper, t_base2gripper = [], []
    for sample in samples:
        T_base_ee = sample["T_base_ee"]
        T_camera_tag = sample["T_camera_tag"]
        T_tag_camera = invert_transform(T_camera_tag)
        T_ee_base = invert_transform(T_base_ee)
        R_world2cam.append(T_tag_camera[:3, :3])
        t_world2cam.append(T_tag_camera[:3, 3].reshape(3, 1))
        R_base2gripper.append(T_ee_base[:3, :3])
        t_base2gripper.append(T_ee_base[:3, 3].reshape(3, 1))

    methods = []
    if hasattr(cv2, "CALIB_ROBOT_WORLD_HAND_EYE_SHAH"):
        methods.append(("SHAH", cv2.CALIB_ROBOT_WORLD_HAND_EYE_SHAH))
    if hasattr(cv2, "CALIB_ROBOT_WORLD_HAND_EYE_LI"):
        methods.append(("LI", cv2.CALIB_ROBOT_WORLD_HAND_EYE_LI))
    if not methods:
        methods = [("default", None)]
    if not hasattr(cv2, "calibrateRobotWorldHandEye"):
        methods = []

    candidates = []
    for method_name, method in methods:
        try:
            if method is None:
                R_camera_base, t_camera_base, R_tag_ee, t_tag_ee = (
                    cv2.calibrateRobotWorldHandEye(
                        R_world2cam, t_world2cam,
                        R_base2gripper, t_base2gripper,
                    )
                )
            else:
                R_camera_base, t_camera_base, R_tag_ee, t_tag_ee = (
                    cv2.calibrateRobotWorldHandEye(
                        R_world2cam, t_world2cam,
                        R_base2gripper, t_base2gripper,
                        method=method,
                    )
                )
            T_camera_base = np.eye(4, dtype=np.float64)
            T_camera_base[:3, :3] = np.asarray(R_camera_base, dtype=np.float64)
            T_camera_base[:3, 3] = np.asarray(t_camera_base, dtype=np.float64).reshape(3)
            T_tag_ee = np.eye(4, dtype=np.float64)
            T_tag_ee[:3, :3] = np.asarray(R_tag_ee, dtype=np.float64)
            T_tag_ee[:3, 3] = np.asarray(t_tag_ee, dtype=np.float64).reshape(3)
            T_base_camera = invert_transform(T_camera_base)
            T_ee_tag = invert_transform(T_tag_ee)
            metrics = calibration_residuals(samples, T_base_camera, T_ee_tag)
            score = metrics["translation_rms_m"] + 0.05 * metrics["rotation_rms_rad"]
            if math.isfinite(score):
                candidates.append((score, method_name, T_base_camera, T_ee_tag, metrics))
        except cv2.error as exc:
            print(f"[solver] {method_name} failed: {exc}", file=sys.stderr)

    # Older OpenCV builds may not expose calibrateRobotWorldHandEye. The
    # equivalent eye-to-hand form of calibrateHandEye is a tested fallback:
    # pass ^E T_B (the inverse robot pose) and ^C T_M, which returns ^B T_C.
    if not candidates and hasattr(cv2, "calibrateHandEye"):
        handeye_methods = []
        for name, attr in (
            ("PARK", "CALIB_HAND_EYE_PARK"),
            ("DANIILIDIS", "CALIB_HAND_EYE_DANIILIDIS"),
            ("HORAUD", "CALIB_HAND_EYE_HORAUD"),
            ("TSAI", "CALIB_HAND_EYE_TSAI"),
        ):
            if hasattr(cv2, attr):
                handeye_methods.append((name, getattr(cv2, attr)))
        for name, method in handeye_methods:
            try:
                R_base_camera, t_base_camera = cv2.calibrateHandEye(
                    R_base2gripper,
                    t_base2gripper,
                    [s["T_camera_tag"][:3, :3] for s in samples],
                    [s["T_camera_tag"][:3, 3].reshape(3, 1) for s in samples],
                    method=method,
                )
                T_base_camera = np.eye(4, dtype=np.float64)
                T_base_camera[:3, :3] = np.asarray(R_base_camera, dtype=np.float64)
                T_base_camera[:3, 3] = np.asarray(t_base_camera, dtype=np.float64).reshape(3)
                T_ee_tag_list = [
                    invert_transform(s["T_base_ee"]) @ T_base_camera @ s["T_camera_tag"]
                    for s in samples
                ]
                T_ee_tag = average_transforms(T_ee_tag_list)
                metrics = calibration_residuals(samples, T_base_camera, T_ee_tag)
                score = metrics["translation_rms_m"] + 0.05 * metrics["rotation_rms_rad"]
                if math.isfinite(score):
                    candidates.append((score, name + "_HANDEYE_FALLBACK", T_base_camera, T_ee_tag, metrics))
            except cv2.error as exc:
                print(f"[solver] fallback {name} failed: {exc}", file=sys.stderr)

    if not candidates:
        raise RuntimeError("OpenCV 的 robot-world/hand-eye 求解失败")
    candidates.sort(key=lambda item: item[0])
    return candidates


def calibration_residuals(samples, T_base_camera, T_ee_tag):
    translation_errors, rotation_errors = [], []
    per_sample = []
    for index, sample in enumerate(samples):
        T_robot = sample["T_base_ee"] @ T_ee_tag
        T_vision = T_base_camera @ sample["T_camera_tag"]
        t_err, r_err = transform_error(T_vision, T_robot)
        translation_errors.append(t_err)
        rotation_errors.append(r_err)
        per_sample.append({
            "sample": index,
            "label": str(sample.get("label", index)),
            "translation_error_m": float(t_err),
            "rotation_error_rad": float(r_err),
            "reprojection_error_px_median": (
                None if sample.get("reprojection_error_px_median") is None
                else float(sample["reprojection_error_px_median"])
            ),
        })
    t = np.asarray(translation_errors)
    r = np.asarray(rotation_errors)
    return {
        "translation_mean_m": float(np.mean(t)),
        "translation_median_m": float(np.median(t)),
        "translation_rms_m": float(np.sqrt(np.mean(t * t))),
        "translation_max_m": float(np.max(t)),
        "rotation_mean_rad": float(np.mean(r)),
        "rotation_median_rad": float(np.median(r)),
        "rotation_rms_rad": float(np.sqrt(np.mean(r * r))),
        "rotation_max_rad": float(np.max(r)),
        # Keep per-pose closure errors: a low image reprojection error alone
        # cannot reveal which robot/camera pose is inconsistent.
        "per_sample": per_sample,
    }


def check_rotation_excitation(samples):
    """Measure directional excitation and maximum separation between poses."""
    from cv2 import Rodrigues

    if len(samples) < 2:
        return np.zeros(3), 0.0
    rotations = [sample["T_base_ee"][:3, :3] for sample in samples]
    R0 = rotations[0]
    vectors = []
    for rotation in rotations[1:]:
        rvec, _ = Rodrigues(R0.T @ rotation)
        vectors.append(rvec.reshape(3))
    matrix = np.stack(vectors)
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    padded = np.zeros(3)
    padded[:len(singular_values)] = singular_values
    max_angle_deg = math.degrees(max(
        rotation_error_rad(first, second) for first, second in combinations(rotations, 2)
    ))
    return padded, max_angle_deg


def write_outputs(args, samples, T_base_camera, T_ee_tag, method_name,
                  metrics, solver_metrics, camera_metadata, tag_id):
    import cv2

    args.output_dir.mkdir(parents=True, exist_ok=True)
    image_dir = args.output_dir / "captured_rgb"
    image_dir.mkdir(parents=True, exist_ok=True)
    for i, sample in enumerate(samples):
        rgb = sample.get("rgb")
        if rgb is not None:
            image_path = image_dir / f"rgb_{i:03d}_{sample['label']}.png"
            if not cv2.imwrite(str(image_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                raise RuntimeError(f"无法保存采集图像：{image_path}")
    np.save(args.output_dir / "T_base_camera.npy", T_base_camera)
    np.save(args.output_dir / "T_ee_tag.npy", T_ee_tag)
    payload = {
        "convention": "p_base = T_base_camera @ p_camera",
        "T_base_camera": T_base_camera.tolist(),
        "T_ee_tag": T_ee_tag.tolist(),
        "independent_validation_passed": False,
        "robot_can": args.can,
        "robot_side": args.side,
        "tcp_offset_m": list(args.tcp),
        "camera": camera_metadata,
        "solver": method_name,
        "residuals": metrics,
        "solver_comparison": solver_metrics,
        "num_samples": len(samples),
    }
    if args.target == "charuco":
        payload["target"] = charuco_board.geometry(args.square_mm)
        if "global_reprojection" in metrics:
            payload["global_reprojection"] = metrics["global_reprojection"]
            payload["residuals"] = {k: v for k, v in metrics.items() if k != "global_reprojection"}
    else:
        payload.update(tag_id=int(tag_id), tag_family="36h11", tag_size_m=float(args.tag_size))
    (args.output_dir / "calibration.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    raw = []
    for i, sample in enumerate(samples):
        raw.append({
            "sample": i,
            **({"stillness": sample["stillness"]} if "stillness" in sample else {}),
            **({"joint_angles_rad": sample["joint_angles_rad"]} if "joint_angles_rad" in sample else {}),
            **({"charuco_frames": sample["charuco_frames"]} if "charuco_frames" in sample else {}),
            **({"target": payload["target"]} if "target" in payload else {}),
            "label": sample["label"],
            "T_base_ee": sample["T_base_ee"].tolist(),
            "T_camera_tag": sample["T_camera_tag"].tolist(),
            "reprojection_error_px_median": sample["reprojection_error_px_median"],
            "frames_used": sample["frames_used"],
            "camera_metadata": sample["camera_metadata"],
            "rgb_capture": f"captured_rgb/rgb_{i:03d}_{sample['label']}.png",
        })
    (args.output_dir / "calibration_samples.json").write_text(
        json.dumps(raw, indent=2), encoding="utf-8"
    )
    print("\n[calibration] T_base_camera (Camera -> Robot Base):")
    print(np.array2string(T_base_camera, precision=8, suppress_small=True))
    print("\n[calibration] T_ee_tag (target -> EE):")
    print(np.array2string(T_ee_tag, precision=8, suppress_small=True))
    print(f"\n[calibration] solver={method_name}, samples={len(samples)}")
    print(
        f"[calibration] residual: translation RMS={metrics['translation_rms_m'] * 1000:.2f} mm, "
        f"rotation RMS={math.degrees(metrics['rotation_rms_rad']):.2f} deg"
    )
    print("[calibration] per-pose closure residuals (sorted by worst translation/rotation):")
    ordered = sorted(
        metrics.get("per_sample", []),
        key=lambda item: max(
            item["translation_error_m"] / 0.02,
            item["rotation_error_rad"] / math.radians(5.0),
        ),
        reverse=True,
    )
    for item in ordered:
        reprojection = item["reprojection_error_px_median"]
        reprojection_text = "n/a" if reprojection is None else f"{reprojection:.3f} px"
        print(
            f"  {item['label']:12s} {item['translation_error_m'] * 1000:7.2f} mm, "
            f"{math.degrees(item['rotation_error_rad']):6.2f} deg, "
            f"PnP {reprojection_text}"
        )
    print(f"[calibration] saved to: {args.output_dir.resolve()}")


def plan_initial_pose(arm, target, args):
    """Read/solve only: never enable or command the arm."""
    if not goto._settle(arm, args.settle_timeout):
        raise RuntimeError("预定位前机械臂未静止，拒绝运动。")
    angles = list(arm.get_angles())
    if (len(angles) != goto.NUM_JOINTS or
            not all(math.isfinite(float(v)) for v in angles)):
        raise RuntimeError("预定位前关节反馈无效，拒绝运动。")
    best = goto._solve_ik(arm, target, angles, angles, arm.get_joint_limits())
    if best is None:
        raise RuntimeError("初始 TCP 位姿 IK 失败；请换更近且可达的目标。")
    movement, solution, pos_err, rot_err, seed_index = best
    # Check the returned values as well as the CLI input before commanding hardware.
    if (len(solution) != goto.NUM_JOINTS or
            not all(math.isfinite(float(v)) for v in
                    [movement, pos_err, rot_err, *solution])):
        raise RuntimeError("初始 TCP 位姿 IK 返回无效数值，拒绝运动。")
    if pos_err > goto.IK_ACCEPT_POS or rot_err > goto.IK_ACCEPT_ROT:
        raise RuntimeError("初始 TCP 位姿 IK 正运动学校验超差，拒绝运动。")
    delta = max(abs(float(q) - float(a)) for q, a in zip(solution, angles))
    segments = max(1, math.ceil(delta / args.initial_step_max_joint_delta))
    print(
        f"[initial-pose] IK ok | total max joint delta={delta:.3f} rad "
        f"| staged segments={segments} (<= {args.initial_step_max_joint_delta:.3f} rad each) "
        f"| FK residual={pos_err * 1000:.2f} mm/{math.degrees(rot_err):.2f} deg "
        f"| seed={seed_index}", flush=True,
    )
    return list(solution)


def move_initial_pose_staged(arm, target, solution, args):
    """Move a distant initial pose via bounded, settled joint-space segments.

    This avoids rejecting the total displacement, but does not provide collision
    checking or a straight Cartesian path. The caller must verify the full path.
    """
    try:
        start = list(arm.get_angles())
        if (len(start) != goto.NUM_JOINTS or len(solution) != goto.NUM_JOINTS or
                not all(math.isfinite(float(v)) for v in [*start, *solution])):
            raise RuntimeError("预定位关节角反馈或 IK 解无效")
        delta = max(abs(float(q) - float(a)) for q, a in zip(solution, start))
        estimated_segments = max(1, math.ceil(delta / args.initial_step_max_joint_delta))
        print(f"[initial-pose] 分段预定位：预计至少 {estimated_segments} 段；"
              f"总最大关节位移 {delta:.3f} rad。请逐段观察，必要时立即急停。", flush=True)
        current = start
        index = 0
        while True:
            remaining = max(abs(float(q) - float(a)) for q, a in zip(solution, current))
            # Encoder/IK quantization can leave a few milliradians of residual.
            # Do not command near-zero moves; validate the actual TCP below.
            if remaining <= INITIAL_JOINT_CONVERGENCE_TOL:
                break
            if index >= 1000:
                raise RuntimeError("预定位分段数异常，停止后续运动")
            fraction = min(1.0, args.initial_step_max_joint_delta / remaining)
            waypoint = [
                float(a) + (float(q) - float(a)) * fraction
                for a, q in zip(current, solution)
            ]
            step_delta = max(abs(q - a) for q, a in zip(waypoint, current))
            if step_delta > args.initial_step_max_joint_delta + 1e-9:
                raise RuntimeError("内部错误：预定位分段超过单段关节位移限制")
            index += 1
            print(f"[initial-pose] segment {index} (estimated >= {estimated_segments}): "
                  f"max joint delta={step_delta:.3f} rad", flush=True)
            arm.move_j(waypoint, blocking=True)
            if not goto._settle(arm, args.settle_timeout):
                raise RuntimeError(f"预定位第 {index} 段未能稳定")
            actual_angles = list(arm.get_angles())
            if (len(actual_angles) != goto.NUM_JOINTS or
                    not all(math.isfinite(float(v)) for v in actual_angles)):
                raise RuntimeError(f"预定位第 {index} 段关节反馈无效")
            feedback_error = max(
                abs(float(a) - float(q)) for a, q in zip(actual_angles, waypoint)
            )
            if feedback_error > max(0.05, args.initial_step_max_joint_delta * 0.5):
                raise RuntimeError(
                    f"预定位第 {index} 段关节反馈偏差 "
                    f"{feedback_error:.3f} rad，停止后续运动"
                )
            progress = max(abs(float(q) - float(a)) for q, a in zip(solution, actual_angles))
            if progress >= remaining - 1e-5:
                raise RuntimeError(f"预定位第 {index} 段没有朝目标有效推进，停止后续运动")
            current = actual_angles
        actual = arm.get_pose()
        pos_err, rot_err = goto._pose_errors(target, actual)
        if (not math.isfinite(pos_err) or not math.isfinite(rot_err) or
                pos_err > args.position_tolerance or rot_err > args.rotation_tolerance):
            raise RuntimeError(
                f"预定位最终 TCP 超差：{pos_err * 1000:.2f} mm/"
                f"{math.degrees(rot_err):.2f} deg"
            )
        print(f"[robot] initial-pose arrived | {pos_err * 1000:.2f} mm / "
              f"{math.degrees(rot_err):.2f} deg", flush=True)
        return actual
    except (Exception, KeyboardInterrupt):
        try:
            arm.emergency_stop()
        except Exception:
            pass
        raise


def move_checked_joints(arm, target, solution, args, label):
    """Execute the checked IK solution, without a second SDK move_p IK solve.

    The caller owns enable/disable. This is joint-space point motion, NOT a
    straight TCP path, and there is no collision checking.
    """
    try:
        angles = list(arm.get_angles())
        if (len(solution) != goto.NUM_JOINTS or len(angles) != goto.NUM_JOINTS or
                not all(math.isfinite(float(v)) for v in [*solution, *angles])):
            raise RuntimeError("关节角反馈或 IK 解无效")
        delta = max(abs(float(q) - float(a)) for q, a in zip(solution, angles))
        if delta > args.max_joint_delta:
            raise RuntimeError(f"最新反馈关节位移 {delta:.3f} rad 超过上限，拒绝运动")
        arm.move_j(list(solution), blocking=True)
        if not goto._settle(arm, args.settle_timeout):
            raise RuntimeError(f"未能于 {args.settle_timeout}s 内稳定")
        actual = arm.get_pose()
        pos_err, rot_err = goto._pose_errors(target, actual)
        if (not math.isfinite(pos_err) or not math.isfinite(rot_err) or
                pos_err > args.position_tolerance or rot_err > args.rotation_tolerance):
            raise RuntimeError(
                f"实际位姿超差：{pos_err * 1000:.2f} mm/{math.degrees(rot_err):.2f} deg"
            )
        print(f"[robot] {label}: arrived | {pos_err * 1000:.2f} mm / "
              f"{math.degrees(rot_err):.2f} deg", flush=True)
        return actual
    except (Exception, KeyboardInterrupt):
        try:
            arm.emergency_stop()
        except Exception:
            pass
        raise



def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Use a moving ChArUco board or AprilTag on the robot hand to calibrate the fixed Head Camera."
    )
    parser.add_argument("--serial", required=True, help="Orbbec Gemini serial number")
    parser.add_argument("--camera-name", default="gemini")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--no-launch-driver", action="store_true")
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument("--no-rgb-denoise", action="store_true",
                        help="Use unfiltered RGB for target detection and preview")
    parser.add_argument("--can", default="can_right_arm")
    parser.add_argument("--side", choices=("left", "right"), default="right")
    parser.add_argument("--tcp", nargs=3, type=float, default=[0.0, 0.0, 0.0],
                        metavar=("DX", "DY", "DZ"),
                        help="Use one consistent SDK TCP offset for the entire calibration")
    parser.add_argument("--initial-pose", nargs=6, type=float,
                        metavar=("X", "Y", "Z", "RX", "RY", "RZ"),
                        help="Move to this starting TCP pose, then continue full calibration (unless --initial-pose-only); URDF base, m/rad")
    parser.add_argument("--initial-pose-only", action="store_true",
                        help="Preposition then show RGB-D without tag detection/calibration; requires --initial-pose")
    charuco_board.add_options(parser)
    stillness.add_arguments(parser)
    parser.add_argument("--tag-id", type=int, default=None,
                        help="AprilTag ID; if omitted, first detected tag is selected")
    parser.add_argument("--tag-size", type=float, default=None,
                        help="Physical side length of the black AprilTag square, in meters")
    parser.add_argument("--translation-step", type=float, default=0.025,
                        help="Symmetric XYZ offset around current pose, in meters (default: 25 mm)")
    parser.add_argument("--rotation-step-deg", type=float, default=18.0,
                        help="Symmetric RX/RY/RZ offset around current pose, in degrees (default: 18 deg)")
    parser.add_argument("--velocity", type=float, default=0.10, help="Joint velocity limit rad/s (default: 0.10)")
    parser.add_argument("--acceleration", type=float, default=1.0, help="Joint acceleration limit rad/s^2 (default: 1.0, SDK minimum)")
    parser.add_argument("--initial-step-max-joint-delta", type=float, default=0.20,
                        help="Maximum per-segment joint delta during initial positioning; total travel is staged")
    parser.add_argument("--max-joint-delta", type=float, default=0.30,
                        help="Skip a calibration waypoint if any joint moves more than this from prior solution")
    parser.add_argument("--settle-timeout", type=float, default=4.0)
    parser.add_argument("--position-tolerance", type=float, default=0.006, help="Maximum target position error; stop motion on excess, m")
    parser.add_argument("--rotation-tolerance", type=float, default=0.05, help="Maximum target orientation error; stop motion on excess, rad")
    parser.add_argument("--frames-per-pose", type=int, default=15)
    parser.add_argument("--capture-timeout", type=float, default=10.0)
    parser.add_argument("--max-reprojection-error", type=float, default=2.5)
    parser.add_argument("--min-samples", type=int, default=10)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--check-only", action="store_true",
                        help="No enable/motion; with --initial-pose check only its IK (no camera/visibility check)")
    parser.add_argument("--preview-only", action="store_true",
                        help="Show RGB and registered depth without arm access; --target charuco overlays corners")
    args = parser.parse_args(argv)
    charuco_board.configure(parser, args, manual=False)
    stillness.validate(parser, args)
    if args.output_dir is None:
        args.output_dir = DATA_DIR
    if not args.serial.strip():
        parser.error("--serial 不能为空")
    if min(args.width, args.height, args.fps, args.frames_per_pose, args.min_samples) <= 0:
        parser.error("图像尺寸、FPS、frames-per-pose 和 min-samples 必须为正数")
    if args.initial_pose_only and args.initial_pose is None:
        parser.error("--initial-pose-only 必须提供 --initial-pose")
    if args.preview_only and (args.initial_pose is not None or args.initial_pose_only or args.check_only):
        parser.error("--preview-only 不可与初始位姿或 --check-only 同用")
    if args.initial_pose_only and args.no_preview and not args.check_only:
        parser.error("--initial-pose-only 需要 RGB-D 窗口，不能与 --no-preview 同用")
    numeric = [*args.tcp, args.translation_step, args.rotation_step_deg,
               args.velocity, args.acceleration, args.initial_step_max_joint_delta,
               args.max_joint_delta, args.capture_timeout, args.settle_timeout, args.position_tolerance,
               args.rotation_tolerance, args.max_reprojection_error]
    numeric += args.initial_pose or []
    if args.tag_size is not None:
        numeric.append(args.tag_size)
    if not all(math.isfinite(v) for v in numeric):
        parser.error("位姿、尺寸、速度、容差和超时参数必须为有限数值（不接受 NaN/Inf）")
    if (args.target == "apriltag" and not args.preview_only and not args.initial_pose_only and
            (args.tag_size is None or args.tag_size <= 0)):
        parser.error("标定时必须提供正数 --tag-size")
    if args.preview_only and args.no_preview:
        parser.error("--preview-only 需要显示窗口，不能与 --no-preview 同用")
    if not 0 < args.translation_step <= 0.05:
        parser.error("translation-step 必须在 (0, 0.05] m 内；更大位移需要人工拆分并重新检查路径")
    if not 0 < args.rotation_step_deg <= 25.0:
        parser.error("rotation-step-deg 必须在 (0, 25] deg 内；更大角度需要人工确认路径")
    if not 0 < args.velocity <= 50 or not 1 <= args.acceleration <= 50:
        parser.error("SDK 要求 0 < velocity <= 50 rad/s，1 <= acceleration <= 50 rad/s²")
    if not 0 < args.initial_step_max_joint_delta <= 0.30:
        parser.error("initial-step-max-joint-delta 必须在 (0, 0.30] rad 内")
    if args.max_joint_delta <= 0:
        parser.error("max-joint-delta 必须为正数")
    if args.capture_timeout <= 0 or args.settle_timeout <= 0:
        parser.error("timeout 参数必须为正数")
    if args.tag_id is not None and args.tag_id < 0:
        parser.error("--tag-id 必须为非负整数")
    if args.max_reprojection_error <= 0:
        parser.error("--max-reprojection-error 必须为正数")
    if args.position_tolerance <= 0 or args.rotation_tolerance <= 0:
        parser.error("位姿容差必须为正数")
    return args


def run(args):
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("无法导入 OpenCV，请使用已安装 cv2 的 venv。") from exc
    if args.preview_only:
        return run_preview_only(args, cv2)
    try:
        from workspace_sdk import use_sdk
        use_sdk("arm")
        from linkerbot_arm import A7, Pose
    except ImportError as exc:
        raise RuntimeError(
            "无法导入 cv2 / linkerbot_arm。请 source ROS 2 后使用已安装 SDK 的 venv。"
        ) from exc

    # Preposition-only deliberately bypasses the native AprilTag detector.
    detect_fn = None
    if not args.initial_pose_only and not (args.initial_pose and args.check_only):
        if not hasattr(cv2, "calibrateRobotWorldHandEye") and not hasattr(cv2, "calibrateHandEye"):
            raise RuntimeError("当前 OpenCV 缺少 robot-world/hand-eye 求解接口，请升级 OpenCV。")
        detect_fn = make_target_detector(cv2, args)

    camera = None
    arm = None
    enabled = False
    motion_confirmed = False
    try:
        # Initial-pose check-only is pure robot IK, not a visibility check.
        if not (args.initial_pose and args.check_only):
            camera = OrbbecCamera(args)
        from can_identity import resolve_arm
        try:
            can = resolve_arm(args.can, args.side)
            arm = A7(
                side=args.side,
                interface_name=can,
                tcp_offset=list(args.tcp),
                world_frame="urdf",
            )
        except Exception as exc:
            raise RuntimeError(
                f"连接 A7 失败（CAN={args.can}, side={args.side}）：{exc}。"
                "检查 CAN、供电以及是否有其他进程占用该接口。"
            ) from exc

        current_pose = arm.get_pose()
        current_angles = list(arm.get_angles())
        print("[robot] current TCP:", [round(v, 5) for v in pose_values(current_pose)])
        print("[robot] current joints:", [round(float(v), 4) for v in current_angles])
        print("[setup] 确认 Head 在整个标定期间保持固定角度。")
        print("[setup] 标定板必须贴在 O6 手掌背面等刚性、不活动的位置。")
        if args.target == "charuco":
            print(f"[setup] ChArUco {charuco_board.geometry(args.square_mm)}")
        if args.tag_size is not None:
            print(f"[setup] Tag 黑色方框边长={args.tag_size * 1000:.1f} mm。请核对实际尺寸。")
        print(f"[robot] limits: velocity={args.velocity:.3f} rad/s, "
              f"acceleration={args.acceleration:.3f} rad/s²; joint delta <= {args.max_joint_delta:.3f} rad")

        if args.initial_pose is not None:
            target = Pose.from_list(list(args.initial_pose))
            print("[initial-pose] target TCP:", pose_values(target))
            plan_initial_pose(arm, target, args)
            if args.check_only:
                print("[check-only] 仅完成初始位姿 IK 预检；没有使能或运动。"
                      "未验证目标处 标定板可见性，也未预检后续标定轨迹。")
                return 0
            print("\n即将低速分段预定位，随后自动采集并执行已通过 IK 预检的标定路点。")
            print("请确认整个预定位和标定运动范围无人员、障碍物及线缆风险；无碰撞检测，TCP 路径不保证直线；急停必须可触达。")
            if input("确认整个流程只需输入一次 MOVE（其他输入取消）：").strip() != "MOVE":
                print("已取消；机械臂未使能、未运动。")
                return 0
            motion_confirmed = True
            # Set flag before enable so partial-enable failures are cleaned up too.
            enabled = True
            arm.enable()
            arm.set_velocities([args.velocity] * goto.NUM_JOINTS)
            arm.set_accelerations([args.acceleration] * goto.NUM_JOINTS)
            # Operator confirmation/enable may change the feedback: recompute IK.
            solution = plan_initial_pose(arm, target, args)
            move_initial_pose_staged(arm, target, solution, args)
            if args.initial_pose_only:
                print("[initial-pose-only] 已预定位，仅显示 RGB-D，不检测 Tag、不自动搜索。"
                      "退出预览后会失能；请做好机械支撑。")
                return run_preview_only(args, cv2, camera=camera)

        # Capture at the stationary starting pose, after optional preposition.
        if not goto._settle(arm, args.settle_timeout):
            raise RuntimeError("机械臂当前状态不够稳定；请等待停止后重新运行。")
        initial_pose_before = arm.get_pose()
        try:
            initial_capture, selected_tag_id = capture_tag_pose(
                camera, cv2, detect_fn, args, "initial", args.tag_id, 0, arm=arm
            )
        except KeyboardInterrupt:
            if not enabled:
                raise
            print("[tag] 用户在初始检测时请求停止；不失能，转入保持界面。", flush=True)
            initial_capture, selected_tag_id = None, args.tag_id
        if initial_capture is None and enabled:
            try:
                arm.emergency_stop()
                print("[hold] 已向电机发送当前位置保持指令。", flush=True)
            except Exception as exc:
                print(f"[hold] 当前位置保持指令失败；仍保持电机使能：{exc}", file=sys.stderr, flush=True)
        while initial_capture is None and enabled:
            if not wait_for_tag_retry_or_disable(camera, cv2, args, "initial"):
                print("[tag] 操作者明确选择解除保持；机械臂将失能退出。", flush=True)
                arm.disable()
                enabled = False
                return 2
            if not goto._settle(arm, args.settle_timeout):
                print("[tag] 重试前机械臂未稳定；继续保持，不移动。", flush=True)
                continue
            initial_pose_before = arm.get_pose()
            try:
                initial_capture, selected_tag_id = capture_tag_pose(
                    camera, cv2, detect_fn, args, "initial", args.tag_id, 0, arm=arm
                )
            except KeyboardInterrupt:
                print("[tag] 检测已中断；机械臂继续保持当前位置。", flush=True)
                initial_capture, selected_tag_id = None, args.tag_id
        if initial_capture is None:
            raise RuntimeError(
                "当前姿态无法稳定检测标定板，未开始标定采样运动。"
                "机械臂未使能或当前未启用预定位保持。"
                "请检查 标定板可见性、家族、尺寸、清晰度和光照。"
            )
        initial_pose_after = arm.get_pose()
        initial_drift_pos, initial_drift_rot = goto._pose_errors(
            initial_pose_before, initial_pose_after
        )
        if initial_drift_pos > 0.0015 or initial_drift_rot > math.radians(0.5):
            raise RuntimeError("初始图像采集期间机械臂发生移动；请重新运行标定。")
        samples = [dict(initial_capture, label="initial", T_base_ee=pose_to_matrix(initial_pose_after))]
        camera_metadata = initial_capture["camera_metadata"]
        current_pose = initial_pose_after
        current_angles = list(arm.get_angles())
        if selected_tag_id is None:
            raise RuntimeError("未能确定标定目标")

        targets = generate_waypoints(
            Pose, current_pose, args.translation_step, args.rotation_step_deg
        )
        print(
            f"[calibration] planned excitation: ±{args.translation_step * 1000:.0f} mm "
            f"per base XYZ axis; ±{args.rotation_step_deg:.1f} deg per RX/RY/RZ axis "
            "plus mixed rotations. IK preflight may skip unreachable/large joint steps; "
            "there is no collision checking.",
            flush=True,
        )
        limits = arm.get_joint_limits()
        planned = []
        seed_angles = list(current_angles)
        skipped = []
        for label, target in targets:
            best = goto._solve_ik(
                arm, target, seed_angles, seed_angles, limits
            )
            if best is None:
                skipped.append((label, "IK failed"))
                continue
            movement, solution, pos_err, rot_err, seed_index = best
            if movement > args.max_joint_delta:
                skipped.append((label, f"joint delta {movement:.3f} rad > {args.max_joint_delta:.3f}"))
                continue
            planned.append((label, target, solution))
            seed_angles = list(solution)
            print(
                f"[preflight] {label:10s} IK ok | max joint delta={movement:.3f} rad "
                f"| FK residual={pos_err * 1000:.2f} mm/{math.degrees(rot_err):.2f} deg "
                f"| seed={seed_index}"
            )
        for label, reason in skipped:
            print(f"[preflight] skip {label}: {reason}")
        print(f"[preflight] planned={len(planned)} + initial=1")
        planned_samples = samples + [
            {"T_base_ee": pose_to_matrix(target)} for _label, target, _solution in planned
        ]
        planned_singular, planned_span_deg = check_rotation_excitation(planned_samples)
        print(
            f"[preflight] estimated rotation span={planned_span_deg:.2f} deg, "
            f"second-axis excitation={math.degrees(planned_singular[1]):.2f} deg "
            "(required: 15 deg / 8 deg)", flush=True,
        )
        if len(planned) + 1 < args.min_samples:
            raise RuntimeError(
                f"只有 {len(planned) + 1} 个可用目标，少于 min-samples={args.min_samples}。"
                "可以减小 --translation-step / --rotation-step-deg，或调整机械臂当前姿态。"
            )
        print(
            f"[calibration] 起始姿态标定板 已采集；完整外参求解还需要移动采集 "
            f"{len(planned)} 个姿态（总计至少 {len(planned) + 1} 组样本）。"
        )
        if args.check_only:
            print("[check-only] 已完成相机检测和 IK 预检；没有使能或移动机械臂。")
            return 0

        if not motion_confirmed:
            print("\n即将执行 IK 预检通过的自动标定运动。请确认：")
            print("  1) 机械臂工作空间无人员、障碍物和线缆缠绕风险；")
            print("  2) 标定板清晰可见且固定牢靠；")
            print("  3) Head 在整个采集期间保持固定角度；")
            print("  4) 所有已显示的标定路点及路径均无碰撞风险；急停可触达。")
            answer = input("确认后输入一次 MOVE 开始（其他输入均取消）：").strip()
            if answer != "MOVE":
                print("已取消标定；机械臂未开始标定运动。")
                return 0
            motion_confirmed = True
        else:
            print("[safety] 已在预定位前确认整个流程；开始执行 IK 预检通过的标定路点，不再重复询问 MOVE。", flush=True)

        if not enabled:
            enabled = True
            arm.enable()
        arm.set_velocities([args.velocity] * goto.NUM_JOINTS)
        arm.set_accelerations([args.acceleration] * goto.NUM_JOINTS)

        for index, (label, target, _planned_solution) in enumerate(planned, start=1):
            current_angles = list(arm.get_angles())
            best = goto._solve_ik(
                arm, target, current_angles, current_angles, arm.get_joint_limits()
            )
            if best is None:
                print(f"[robot] {label}: runtime IK failed; skip", flush=True)
                continue
            movement, solution, _pos_err, _rot_err, _seed_index = best
            if movement > args.max_joint_delta:
                print(
                    f"[robot] {label}: runtime joint delta {movement:.3f} rad exceeds limit; skip",
                    flush=True,
                )
                continue
            print(f"\n[robot] moving {index}/{len(planned)}: {label}", flush=True)
            actual_before = move_checked_joints(arm, target, solution, args, label)

            capture, selected_tag_id = capture_tag_pose(
                camera, cv2, detect_fn, args, label, selected_tag_id, index, arm=arm
            )
            if capture is None:
                continue
            actual_after = arm.get_pose()
            drift_pos, drift_rot = goto._pose_errors(actual_before, actual_after)
            if drift_pos > 0.0015 or drift_rot > math.radians(0.5):
                print(
                    f"[robot] {label}: 采图期间末端发生漂移 "
                    f"({drift_pos * 1000:.2f} mm/{math.degrees(drift_rot):.2f} deg)，样本丢弃",
                    flush=True,
                )
                continue

            T_base_ee = pose_to_matrix(actual_after)
            samples.append(dict(capture, label=label, T_base_ee=T_base_ee))
            print(
                f"[capture] accepted {label}: total samples={len(samples)}, "
                f"PnP median reprojection={capture['reprojection_error_px_median']:.2f}px",
                flush=True,
            )

        if len(samples) < args.min_samples:
            raise RuntimeError(
                f"有效样本只有 {len(samples)} 组，少于 {args.min_samples}。"
                "未输出外参。请检查 标定板可见性、减小运动幅度或增加采集姿态。"
            )

        singular_values, max_rotation_deg = check_rotation_excitation(samples)
        print(
            "[calibration] robot rotation excitation singular values:",
            np.round(singular_values, 5).tolist(),
            f"max pairwise rotation={max_rotation_deg:.2f} deg",
        )
        # The former 5 deg / 2 deg cutoffs allowed weakly excited runs to be
        # accepted. Require a materially wider rotation span and two excited
        # axes before solving, while still allowing the IK preflight to skip
        # individual targets that are not safely reachable from the last pose.
        if max_rotation_deg < 15.0 or singular_values[1] < math.radians(8.0):
            raise RuntimeError(
                f"机器人旋转激励不足：采集姿态之间的最大转角为 {max_rotation_deg:.2f} deg（至少 15 deg），"
                f"第二方向激励为 {math.degrees(singular_values[1]):.2f} deg（至少 8 deg）。"
                "请核对旋转路点是否因 IK、关节步长或 标定板漏检被跳过。"
            )

        T_base_camera, T_ee_tag, method_name, metrics, solver_metrics = (
            solve_eye_to_hand(cv2, samples, weighting=args.weighting)
        )
        write_outputs(
            args, samples, T_base_camera, T_ee_tag, method_name,
            metrics, solver_metrics, camera_metadata, selected_tag_id,
        )
        if metrics["translation_rms_m"] > 0.02 or metrics["rotation_rms_rad"] > math.radians(5):
            print(
                "[warning] 标定残差偏大。请检查 标定板尺寸、固定刚性、相机内参、机器人 FK 和运动激励；"
                "当前结果已保存，但建议不要直接用于精细抓取。",
                file=sys.stderr,
            )
        else:
            print("[calibration] 残差检查通过。仍建议用独立姿态验证外参。")
        return 0
    except (Exception, KeyboardInterrupt):
        if enabled and arm is not None:
            try:
                arm.emergency_stop()
            except Exception:
                pass
        raise
    finally:
        if enabled and arm is not None:
            try:
                arm.disable()
            except Exception as exc:
                print(f"[robot] disable failed: {exc}", file=sys.stderr)
        if arm is not None:
            try:
                arm.close()
            except Exception as exc:
                print(f"[robot] close failed: {exc}", file=sys.stderr)
        if camera is not None:
            camera.close()
        if not args.no_preview:
            try:
                import cv2
                cv2.destroyAllWindows()
            except Exception:
                pass


def main(argv=None):
    args = parse_args(argv)
    try:
        return run(args)
    except KeyboardInterrupt:
        print("\n[calibration] interrupted by user", file=sys.stderr, flush=True)
        return 130
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"[calibration] ERROR: {exc}", file=sys.stderr, flush=True)
        return 1


def cli():
    with runlog.session('calibrate_eye_to_hand'):
        raise SystemExit(main())


if __name__ == "__main__":
    cli()
