"""U009 FoundationPose registration and grasp-library coordinate conversion."""
from __future__ import annotations

import runlog

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FDPOSE = ROOT / "vision/foundationpose"
CONFIG = ROOT / "vision/dn110_u009_grasp.json"

# FoundationPose can return the same visible U009 with a 180° axial
# equivalent.  Keep the hypothesis generation here; grasp_pipe.py scores the
# hypotheses against the robot IK before selecting one for planning.
RY180_OBJECT = np.diag([-1.0, 1.0, -1.0, 1.0])


def apply_orientation_hypothesis(T_base_object, hypothesis):
    """Return a validated object pose under a named orientation hypothesis."""
    transform = rigid_transform(T_base_object, "T_base_object_m")
    if hypothesis == "raw":
        return transform.copy()
    if hypothesis == "ry180":
        return transform @ RY180_OBJECT
    raise ValueError(f"unknown FoundationPose orientation hypothesis: {hypothesis!r}")


def orientation_hypotheses(T_base_object, mode="auto"):
    """Yield (name, pose) hypotheses in deterministic priority order."""
    if mode == "raw":
        names = ("raw",)
    elif mode == "ry180":
        names = ("ry180",)
    elif mode == "auto":
        names = ("raw", "ry180")
    else:
        raise ValueError(f"unknown FoundationPose orientation mode: {mode!r}")
    return [(name, apply_orientation_hypothesis(T_base_object, name)) for name in names]


def rigid_transform(value, name):
    transform = np.asarray(value, dtype=float)
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-8)
            or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(transform[:3, :3]), 1, atol=1e-5)):
        raise ValueError(f"{name} must be a finite rigid 4x4 transform")
    return transform


def load_config(object_data):
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    if object_data.get("object_id") != config["object_id"]:
        raise ValueError("FoundationPose U009 configuration does not match grasp-library object_id")
    if not np.allclose(object_data["bounds_object_m"], config["bounds_object_m"], atol=1e-7):
        raise ValueError("Grasp-library object bounds differ from the U009 configuration")
    for relative, expected in config["sha256"].items():
        path = ROOT / relative
        payload = path.read_bytes()
        # The body XML is stored with LF in Git. Hash binary CAD files byte for byte.
        if path.suffix == ".xml":
            payload = payload.replace(b"\r\n", b"\n")
        actual = hashlib.sha256(payload).hexdigest()
        if actual != expected:
            raise ValueError(f"U009 coordinate mapping asset changed: {relative}")
    rigid_transform(config["T_target_object_m"], "T_target_object_m")
    return config


def check_workspace(python, object_data):
    """Check local inference inputs before the robot can stage the CSV trajectory."""
    for path in (
        python,
        FDPOSE / "src/fdpose_perception/fdpose_perception/live_pose.py",
        FDPOSE / "third_party/FoundationPose/estimater.py",
        FDPOSE / "third_party/sam2/sam2/build_sam.py",
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Missing FoundationPose dependency: {path}")
    if not os.access(python, os.X_OK):
        raise PermissionError(f"FoundationPose Python is not executable: {python}")
    load_config(object_data)


def object_pose(result, config, T_base_camera, camera_frame):
    if (result.get("part") != config["part"]
            or result.get("class_name") != config["class_name"]
            or result.get("class_id") != config["class_id"]):
        raise ValueError("FoundationPose result must identify DN110-U009 / 中财PVC110直弯")
    if result.get("frame_id") != camera_frame:
        raise ValueError("FoundationPose camera frame differs from calibration")
    if result.get("orientation_mode") != "raw":
        raise ValueError("Grasp planning requires the raw U009 orientation")
    if result.get("validation", {}).get("accepted") is not True:
        raise ValueError("FoundationPose registration failed projection/depth validation")
    camera_target = rigid_transform(result["T_camera_target_m"], "T_camera_target_m")
    if camera_target[2, 3] <= 0:
        raise ValueError("FoundationPose target must be in front of the camera")
    return (rigid_transform(T_base_camera, "T_base_camera") @ camera_target
            @ rigid_transform(config["T_target_object_m"], "T_target_object_m"))


def add_arguments(parser):
    parser.add_argument("--perception", choices=("foundationpose", "rgbd-cad", "rgbd-fast"),
                        default="foundationpose", help="Object-pose backend (default: foundationpose)")
    parser.add_argument("--foundationpose-python", type=Path,
                        default=Path(os.environ.get("FDPOSE_PYTHON") or ROOT / ".venvs/fdpose-unified/bin/python"),
                        help="Spark CUDA/TensorRT Python executable")
    parser.add_argument("--foundationpose-timeout", type=float, default=180.,
                        help="Maximum seconds for one RGB-D FoundationPose registration")
    parser.add_argument("--orientation-hypothesis", choices=("auto", "raw", "ry180"),
                        default=os.environ.get("FDPOSE_ORIENTATION_HYPOTHESIS", "auto"),
                        help="U009 object orientation hypothesis; auto probes raw and Ry180 with IK")
    parser.add_argument("--orientation-probe-limit", type=int, default=100,
                        help="Number of grasp candidates used by auto orientation probing")
    parser.add_argument("--foundationpose-yolo-confidence", type=float,
                        default=float(os.environ.get("FDPOSE_YOLO_CONFIDENCE", "0.45")),
                        help="YOLO proposal threshold for the Spark Gemini camera")
    parser.add_argument("--foundationpose-edge-margin", type=int,
                        default=int(os.environ.get("FDPOSE_EDGE_MARGIN", "64")),
                        help="Reject detector boxes in this many edge pixels")
    parser.add_argument("--foundationpose-classifier-threshold", type=float,
                        default=float(os.environ.get("FDPOSE_CLASSIFIER_THRESHOLD", "0.0")),
                        help="ConvNeXt acceptance threshold")
    parser.add_argument("--foundationpose-attempts", type=int,
                        default=int(os.environ.get("FDPOSE_ATTEMPTS", "3")),
                        help="Fresh RGB-D registration attempts when the detector misses")


def estimate(args, T_base_camera, object_data, *, belt_roi_px=None, expected_image_size=None):
    import plan_pipe_grasp as planner

    config = load_config(object_data)
    if not np.isfinite(args.foundationpose_timeout) or args.foundationpose_timeout <= 0:
        raise ValueError("--foundationpose-timeout must be positive and finite")
    yolo_confidence = float(getattr(args, "foundationpose_yolo_confidence", 0.45))
    edge_margin = int(getattr(args, "foundationpose_edge_margin", 64))
    classifier_threshold = float(getattr(args, "foundationpose_classifier_threshold", 0.0))
    if not np.isfinite(yolo_confidence) or yolo_confidence < 0:
        raise ValueError("--foundationpose-yolo-confidence must be finite and nonnegative")
    if edge_margin < 0:
        raise ValueError("--foundationpose-edge-margin must be nonnegative")
    if not np.isfinite(classifier_threshold) or not 0 <= classifier_threshold <= 1:
        raise ValueError("--foundationpose-classifier-threshold must be in [0, 1]")
    if not args.foundationpose_python.is_file():
        raise FileNotFoundError(f"FoundationPose Python not found: {args.foundationpose_python}")
    attempts = int(getattr(args, "foundationpose_attempts", 3))
    if attempts < 1:
        raise ValueError("--foundationpose-attempts must be at least 1")
    deadline = time.monotonic() + float(args.foundationpose_timeout)
    result = None
    rgb = depth = intrinsic = evidence = None
    last_error = None
    with TemporaryDirectory(prefix="linkerbot-fdpose-") as temporary:
        temporary_path = Path(temporary)
        for attempt in range(1, attempts + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            rgb, depth, intrinsic, evidence = planner.capture_rgbd(args)
            if evidence["frame_id"] != args.camera_frame:
                raise ValueError("RGB-D camera frame differs from calibration")
            if expected_image_size is not None and tuple(rgb.shape[1::-1]) != tuple(expected_image_size):
                actual_width, actual_height = rgb.shape[1], rgb.shape[0]
                expected_width, expected_height = expected_image_size
                raise ValueError(
                    "RGB-D resolution differs from the configured camera resolution: "
                    f"got {actual_width}x{actual_height}, "
                    f"expected {expected_width}x{expected_height}; "
                    "set --width/--height to the running driver resolution"
                )
            if belt_roi_px is not None:
                left, top, right, bottom = belt_roi_px
                if not (0 <= left < right <= rgb.shape[1] and 0 <= top < bottom <= rgb.shape[0]):
                    raise ValueError("Belt ROI is outside the RGB-D image")
            snapshot = temporary_path / f"rgbd-{attempt}.npz"
            output = temporary_path / f"pose-{attempt}.json"
            np.savez(snapshot, rgb=rgb, depth_m=depth, K=intrinsic,
                     frame_id=evidence["frame_id"], stamp_ns=evidence["stamp_ns"])
            command = [str(args.foundationpose_python), "-B", str(Path(__file__).resolve()),
                       "--input", str(snapshot), "--output", str(output)]
            if belt_roi_px is not None:
                command.extend(["--belt-roi", *map(str, belt_roi_px)])
            command.extend([
                "--yolo-confidence", str(yolo_confidence),
                "--edge-margin", str(edge_margin),
                "--classifier-threshold", str(classifier_threshold),
            ])
            environment = dict(os.environ, FDPOSE_ROOT=str(FDPOSE), PYTHONNOUSERSITE="1")
            try:
                subprocess.run(
                    command, check=True, timeout=max(1.0, remaining), env=environment,
                    capture_output=True, text=True,
                )
            except subprocess.CalledProcessError as exc:
                detail = ((exc.stdout or "") + "\n" + (exc.stderr or "")).strip()
                last_error = detail[-2000:] or str(exc)
                retryable = ("did not detect" in last_error or "registration rejected" in last_error)
                if not retryable or attempt >= attempts:
                    raise RuntimeError(f"FoundationPose registration failed: {last_error}") from exc
                print(
                    f"[foundationpose] attempt {attempt}/{attempts} missed the pipe; "
                    "capturing a fresh RGB-D frame",
                    flush=True,
                )
                continue
            result = json.loads(output.read_text(encoding="utf-8"))
            break
    if result is None:
        raise RuntimeError(
            f"FoundationPose did not produce an accepted pose after {attempts} attempts: "
            f"{last_error or 'timeout'}"
        )
    if result.get("stamp_ns") != evidence["stamp_ns"]:
        raise ValueError("FoundationPose result does not belong to the captured RGB-D frame")
    pose = object_pose(result, config, T_base_camera, args.camera_frame)
    evidence.update(result)
    evidence["perception"] = "foundationpose"
    evidence["T_base_object_raw_m"] = pose.tolist()
    # Explicit selection is applied here.  In auto mode grasp_pipe.py probes
    # both hypotheses against the actual A7 IK and updates this field after it
    # has chosen the reachable one.
    hypothesis = getattr(args, "orientation_hypothesis", "auto")
    if hypothesis in ("raw", "ry180"):
        pose = apply_orientation_hypothesis(pose, hypothesis)
        evidence["orientation_hypothesis"] = hypothesis
    else:
        evidence["orientation_hypothesis"] = "raw_pending_ik_probe"
    print("[foundationpose] " + json.dumps(result, ensure_ascii=False), flush=True)
    return pose, evidence, rgb, depth, intrinsic


def register_snapshot(input_path, output_path, belt_roi_px=None, *,
                      yolo_confidence=0.45, edge_margin=64,
                      classifier_threshold=0.0):
    # Load inference in the existing Spark CUDA environment, isolated from the arm SDK.
    os.environ["FDPOSE_ROOT"] = str(FDPOSE)
    sys.path.insert(0, str(FDPOSE / "src/fdpose_perception"))
    from fdpose_perception.live_pose import bootstrap, parse_args
    from fdpose_perception.tracking import load_cad_from_target, prepare_registration
    from fdpose_perception.adapters.foundationpose import make_validate

    args = parse_args([
        "--part", "dn110_u009", "--orientation-mode", "raw", "--serial", "snapshot",
        "--weights", str(FDPOSE / "models/yolo11m_reviewed_20261211_fp16.engine"),
        "--classifier", str(FDPOSE / "models/convnext_zhongcai_3061_fp16.engine"),
        "--classifier-meta", str(FDPOSE / "models/convnext_zhongcai_3061_fp16.json"),
        "--yolo-confidence", str(yolo_confidence),
        "--edge-margin", str(edge_margin),
        "--classifier-threshold", str(classifier_threshold),
    ])
    with np.load(input_path, allow_pickle=False) as snapshot:
        rgb = snapshot["rgb"]
        depth = snapshot["depth_m"]
        intrinsic = snapshot["K"]
        frame_id = str(snapshot["frame_id"].item())
        stamp_ns = int(snapshot["stamp_ns"].item())
    with TemporaryDirectory(prefix="u009-register-") as temporary:
        model = bootstrap(args, FDPOSE, Path(temporary))
        try:
            detection = model.detector.predict(np.ascontiguousarray(rgb[:, :, ::-1]))
            if detection is None:
                raise RuntimeError("YOLO/ConvNeXt did not detect 中财PVC110直弯 in this frame")
            box, _, mask = detection
            if belt_roi_px is not None:
                left, top, right, bottom = belt_roi_px
                if not (left <= box[0] < box[2] <= right and top <= box[1] < box[3] <= bottom):
                    raise RuntimeError("Detected U009 is outside the configured belt ROI")
            candidate = prepare_registration(rgb, depth, intrinsic, args.init_width,
                                             box, mask, model.segmenter.segment_box)
            pose = model.session.register(candidate.rgb, candidate.depth, candidate.K,
                                          candidate.mask, args.est_refine_iter)
            validation = make_validate(model.corners, model.estimator, candidate.K)(
                pose, candidate.box, candidate.depth)
            if not validation["accepted"]:
                raise RuntimeError(f"FoundationPose registration rejected: {validation}")
            result = {
                "part": args.part, "class_id": args.class_id, "class_name": args.class_name,
                "orientation_mode": "raw", "frame_id": frame_id, "stamp_ns": stamp_ns,
                "validation": validation,
                "component_bbox_xywh": [float(box[0]), float(box[1]),
                                        float(box[2] - box[0]), float(box[3] - box[1])],
                "T_camera_target_m": (np.asarray(pose) @ load_cad_from_target(args.geometry)).tolist(),
            }
            Path(output_path).write_text(json.dumps(result, ensure_ascii=False, allow_nan=False),
                                         encoding="utf-8")
        finally:
            model.detector.close()


if __name__ == "__main__":
    with runlog.session('foundationpose_grasp'):
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--input", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--belt-roi", nargs=4, type=int)
        parser.add_argument("--yolo-confidence", type=float, default=0.45)
        parser.add_argument("--edge-margin", type=int, default=64)
        parser.add_argument("--classifier-threshold", type=float, default=0.0)
        options = parser.parse_args()
        register_snapshot(
            options.input, options.output, options.belt_roi,
            yolo_confidence=options.yolo_confidence,
            edge_margin=options.edge_margin,
            classifier_threshold=options.classifier_threshold,
        )
