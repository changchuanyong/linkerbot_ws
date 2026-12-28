"""Offline ChArUco verification and the execution gate. No hardware imports."""
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np


LIMITS = dict(pixel_rms=0.5, check_rms_mm=2.0, check_rms_deg=0.3,
              physical_mean_mm=3.0, physical_max_mm=5.0)
SITES = [f"{level}{r}{c}" for level in ("L", "H") for r in range(1, 4) for c in range(1, 4)]
HEADER = ["site", "camera_x_m", "camera_y_m", "camera_z_m", "base_x_m", "base_y_m", "base_z_m"]


def digest(value):
    raw = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def rigid(value):
    T = np.asarray(value, dtype=float)
    if (T.shape != (4, 4) or not np.isfinite(T).all()
            or not np.allclose(T[3], [0, 0, 0, 1], atol=1e-8)
            or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-6)
            or np.linalg.det(T[:3, :3]) < .99999):
        raise ValueError("invalid rigid transform")
    return T


def read_points(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, []) != HEADER:
            raise ValueError(f"expected CSV header {HEADER}")
        rows = list(reader)
    if len(rows) != 18 or any(len(row) != 7 for row in rows):
        raise ValueError("expected 18 measured camera/base point pairs")
    return {row[0]: [float(v) for v in row[1:]] for row in rows}


def physical_errors(X, points):
    if sorted(points) != sorted(SITES):
        raise ValueError("need 9 unique sites per height (L11..L33, H11..H33)")
    values = np.asarray([points[k] for k in SITES], dtype=float)
    if values.shape != (18, 6) or not np.isfinite(values).all() or np.any(values[:, 2] <= 0):
        raise ValueError("invalid coordinates or non-positive camera Z")
    cam, base = values[:, :3], values[:, 3:]
    for coords in (cam, base):
        if len(np.unique(coords, axis=0)) != 18:
            raise ValueError("duplicate reference points")
    for plane in (base[:9], base[9:]):
        if np.linalg.matrix_rank(plane[:, :2] - plane[:, :2].mean(axis=0)) < 2:
            raise ValueError("reference grid does not span both X and Y")
    if np.min(base[9:, 2]) <= np.max(base[:9, 2]):
        raise ValueError("high and low reference levels must be separated in base Z")
    delta = (cam @ X[:3, :3].T + X[:3, 3] - base) * 1000
    norms = np.linalg.norm(delta, axis=1)
    return dict(physical_mean_mm=float(norms.mean()), physical_max_mm=float(norms.max()),
                bias_xyz_mm=delta.mean(axis=0).tolist(), worst_site=SITES[int(norms.argmax())],
                site_errors={k: dict(delta_mm=d.tolist(), norm_mm=float(n))
                             for k, d, n in zip(SITES, delta, norms)})


def load_batches(fit_dir, check_dir):
    """Check the saved robot/camera identity and disallow reusing a fit frame."""
    def load(folder):
        path = Path(folder)
        meta = json.loads((path / "calibration.json").read_text(encoding="utf-8"))
        samples = json.loads((path / "calibration_samples.json").read_text(encoding="utf-8"))
        if len(samples) != meta["num_samples"] or meta["target"]["type"] != "charuco":
            raise ValueError("invalid ChArUco batch")
        stamps = set()
        for s in samples:
            for key in ("T_base_ee", "T_camera_tag"):
                s[key] = rigid(s[key])
            camera = s["camera_metadata"]
            if s["target"] != meta["target"] or any(
                    camera[k] != meta["camera"][k] for k in ("serial", "frame_id")):
                raise ValueError("mixed camera or board within batch")
            for frame in s["charuco_frames"]:
                t = frame["timestamp_ms"]
                if not math.isfinite(t) or t in stamps:
                    raise ValueError("invalid or repeated frame timestamp")
                stamps.add(t)
                if not math.isclose(frame["square_mm"] / 1000, meta["target"]["square_length_m"]):
                    raise ValueError("inconsistent board scale")
            if not s["charuco_frames"] or len(s["charuco_frames"]) != s["frames_used"]:
                raise ValueError("incomplete frame archive")
        return meta, samples, stamps

    fit, samples, stamps = load(fit_dir)
    check, held, other = load(check_dir)
    if len(samples) < 40 or len(held) < 8 or not stamps.isdisjoint(other):
        raise ValueError("need at least 40 fit and 8 separate check poses without shared frames")
    if (any(fit[k] != check[k] for k in ("target", "robot_side", "tcp_offset_m"))
            or any(fit["camera"][k] != check["camera"][k] for k in ("serial", "frame_id"))):
        raise ValueError("fit/check camera, target, arm or TCP mismatch")
    if len({s["T_base_ee"].tobytes() for s in samples + held}) != len(samples) + len(held):
        raise ValueError("repeated FK pose in fit/check")
    return fit, samples, held


def closure(X, Y, held):
    robot = np.stack([rigid(s["T_base_ee"]) for s in held]) @ Y
    vision = X @ np.stack([rigid(s["T_camera_tag"]) for s in held])
    mm = np.linalg.norm(robot[:, :3, 3] - vision[:, :3, 3], axis=1) * 1000
    traces = np.einsum("nij,nij->n", robot[:, :3, :3], vision[:, :3, :3])
    deg = np.degrees(np.arccos(np.clip((traces - 1) / 2, -1, 1)))
    return dict(check_rms_mm=float(np.sqrt(np.mean(mm**2))),
                check_rms_deg=float(np.sqrt(np.mean(deg**2))),
                check_max_mm=float(mm.max()), check_max_deg=float(deg.max()))


def evaluate(meta, evidence):
    X, Y = rigid(meta["T_base_camera"]), rigid(meta["T_ee_tag"])
    if not evidence["source"].strip() or len(evidence["held"]) < 8 or meta["num_samples"] < 40:
        raise ValueError("missing measurement provenance or insufficient samples")
    metrics = {**physical_errors(X, evidence["points"]), **closure(X, Y, evidence["held"]),
               "pixel_rms": float(evidence["pixel_rms"])}
    failed = [k for k, limit in LIMITS.items() if not 0 <= metrics[k] <= limit]
    if meta.get("global_reprojection", {}).get("accepted") is not True:
        failed.append("global_reprojection")
    return dict(metrics=metrics, failed=failed, limits=LIMITS, passed=not failed)


def validate(meta, samples, held, points, source):
    import cv2
    from .charuco_refinement import pixel_rms

    reprojection = pixel_rms(cv2, samples, rigid(meta["T_base_camera"]), rigid(meta["T_ee_tag"]))
    evidence = dict(version=1, source=source, points=points, pixel_rms=reprojection,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    held=[{k: s[k].tolist() for k in ("T_base_ee", "T_camera_tag")} for s in held])
    report = evaluate(meta, evidence)
    output = dict(meta, independent_validation_passed=report["passed"], validation_evidence=evidence)
    output.pop("validation_digest", None)
    output["validation_digest"] = digest(output)
    return report, output


def require_execution(meta, args):
    """Recheck the frozen evidence, not just a manually editable boolean."""
    try:
        if meta.get("independent_validation_passed") is not True:
            raise ValueError("independent_validation_passed is not true")
        payload = dict(meta)
        saved = payload.pop("validation_digest")
        if digest(payload) != saved or payload["validation_evidence"]["version"] != 1:
            raise ValueError("calibration or evidence changed")
        if (not args.serial or args.serial != meta["camera"]["serial"]
                or args.camera_frame != meta["camera"]["frame_id"]
                or args.side != meta["robot_side"]
                or not np.allclose(args.tcp, meta["tcp_offset_m"], rtol=0, atol=1e-9)):
            raise ValueError("camera, arm or TCP mismatch")
        status = evaluate(payload, payload["validation_evidence"])
        if not status["passed"]:
            raise ValueError(str(status["failed"]))
    except (KeyError, TypeError, AttributeError, ValueError, OverflowError, np.linalg.LinAlgError) as exc:
        raise RuntimeError(f"拒绝 --execute，外参未通过独立验收 ({exc})。请运行 tools/calibration/calibration_quality.py validate。") from exc


def verify_camera(node, namespace, expected_serial):
    from orbbec_camera_msgs.srv import GetDeviceInfo
    from rclpy.executors import SingleThreadedExecutor

    client = node.create_client(GetDeviceInfo, namespace + "/get_device_info")
    executor = SingleThreadedExecutor(context=node.context)
    executor.add_node(node)
    try:
        if not client.wait_for_service(timeout_sec=5.):
            raise RuntimeError("无法核对相机序列号，拒绝执行")
        future = client.call_async(GetDeviceInfo.Request())
        executor.spin_until_future_complete(future, timeout_sec=5.)
        reply = future.result() if future.done() else None
        if not reply or not reply.success or reply.info.serial_number != expected_serial:
            raise RuntimeError("现场相机与已验收外参不匹配或查询失败，拒绝执行")
    finally:
        executor.shutdown()
