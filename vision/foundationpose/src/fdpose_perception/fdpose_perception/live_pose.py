"""Desktop CLI: track a configured part with Orbbec Gemini RGB-D via FoundationPose."""

import argparse
from contextlib import ExitStack
from itertools import product
import json
import logging
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

import cv2
import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[3]
ROOT = Path(os.environ.get("FDPOSE_ROOT", CODE_ROOT)).resolve()
# FoundationPose caches WARP kernels under $PWD/.cache/warp; keep generated files in var/.
os.environ.setdefault("WARP_CACHE_DIR", str(ROOT / "var/cache/warp"))
sys.path.insert(0, str(CODE_ROOT / "src/fdpose_perception"))
from fdpose_perception.camera import RGBDTimeout
from fdpose_perception.adapters.detector import Sam2Segmenter, TargetDetector
from fdpose_perception.adapters.foundationpose import draw_pose, make_validate
from fdpose_perception.adapters.ros2 import PosePublisher
from fdpose_perception.tracking import (
    PosePipeline,
    TrackingSession,
    UNIT_TO_M,
    load_cad_from_target,
)
from fdpose_perception.parts import load_part, validate_engine
from fdpose_perception.pipe_catalog import load_catalog, load_mesh_file, load_pipe_mesh
from fdpose_perception.preview import (
    CameraPreviewWorker,
    PreviewOverlayState,
    _ring_stats,
    make_preview,
)
from fdpose_perception.recording import Recorder, write_json


def add_common_args(parser, root):
    parser.add_argument("--foundationpose", type=Path, default=root / "third_party/FoundationPose")
    target_group = parser.add_mutually_exclusive_group()
    target_group.add_argument(
        "--target",
        metavar="类别名",
        help="按中文类别名选择管件（默认：中财PVC110直接；--list-targets 查看全部）",
    )
    target_group.add_argument("--part", help="Advanced: select an internal CAD profile")
    parser.add_argument("--mesh", type=Path, help="Override the profile mesh")
    parser.add_argument(
        "--mesh-units", choices=tuple(UNIT_TO_M), help="Override the profile mesh units"
    )
    parser.add_argument(
        "--geometry", type=Path, help="Override the profile CAD-to-target transform JSON"
    )
    parser.add_argument(
        "--weights",
        type=Path,
        help="Override the profile YOLO weights, only used with --detector yolo",
    )
    parser.add_argument(
        "--classifier",
        type=Path,
        help="ConvNeXt-Tiny TensorRT engine used after YOLO box proposals",
    )
    parser.add_argument(
        "--classifier-meta",
        type=Path,
        help="Optional ConvNeXt metadata JSON, default is the engine sidecar",
    )
    parser.add_argument(
        "--classifier-threshold",
        type=float,
        default=0.0,
        help="Minimum ConvNeXt Top-1 probability, from 0 to 1",
    )
    parser.add_argument(
        "--yolo-confidence",
        type=float,
        default=0.60,
        help="YOLO candidate confidence used before ConvNeXt classification",
    )
    parser.add_argument(
        "--edge-margin",
        type=int,
        default=64,
        help="Reject candidate boxes touching the left/right image bands",
    )
    parser.add_argument(
        "--detector", choices=("roi-sam2", "yolo"), help="Override the profile detector"
    )
    parser.add_argument(
        "--target-roi",
        nargs=4,
        type=float,
        metavar=("X0", "Y0", "X1", "Y1"),
        help="Normalized pipe box (0..1); without this, --show opens a box selector",
    )
    parser.add_argument(
        "--orientation-mode",
        choices=("raw", "axis-stable"),
        default="raw",
        help="axis-stable adds a stable axial reference for axis-only tasks; roll is unobserved",
    )
    parser.add_argument(
        "--class-id", type=int, help="Override the profile class ID in YOLO weights"
    )
    parser.add_argument(
        "--sam2-checkpoint", type=Path, default=root / "assets/weights/sam2.1_hiera_small.pt"
    )
    parser.add_argument("--camera-namespace", default="/gemini", help="ROS 2 namespace for Orbbec")
    parser.add_argument(
        "--serial",
        help="Expected camera serial number (optional; accepts any Gemini 335L/336L)",
    )
    parser.add_argument(
        "--output", type=Path, help="Export pose JSONL and summaries to a new directory"
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=60,
        help="Tracking frames after initialization, 0 for continuous",
    )
    parser.add_argument(
        "--init-width",
        type=int,
        default=640,
        help="Downscale RGB, depth and mask for registration to this width",
    )
    parser.add_argument(
        "--est-refine-iter", type=int, default=3, help="Registration refinement iterations"
    )
    parser.add_argument(
        "--refine-backend",
        choices=("tensorrt", "pytorch"),
        default="tensorrt",
        help="FoundationPose refine-network backend (default: tensorrt)",
    )
    parser.add_argument(
        "--refine-engine",
        type=Path,
        default=root / "var/engines/foundationpose_refine_fp16.engine",
        help="TensorRT engine built for the target GPU",
    )
    parser.add_argument(
        "--profile-tracking",
        action="store_true",
        help="Export split timings for accepted tracking frames",
    )
    parser.add_argument(
        "--refine-empty-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Clear unused CUDA allocations after each refine call",
    )
    parser.add_argument(
        "--detector-grace-s",
        type=float,
        default=0.5,
        help="Short detector-gap hold in seconds; withhold poses until revalidated (0 disables)",
    )
    parser.add_argument(
        "--detector-check-period",
        type=float,
        default=0.25,
        help="Maximum seconds between detector reviews while tracking (default: 0.25)",
    )


def resolve_part(parser, args):
    """Fill unset arguments from the selected part profile; explicit CLI values win."""
    try:
        profile = load_part(ROOT, args.part)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    for key in ("mesh", "geometry", "weights"):
        if getattr(args, key) is None and profile.get(key):
            setattr(args, key, Path(profile[key]))
    if args.mesh_units is None:
        args.mesh_units = profile["mesh_units"]
    if args.detector is None:
        args.detector = profile.get("detector", "yolo")
    if args.class_id is None:
        args.class_id = profile.get("class_id", 0)
    args.class_name = profile.get("class_name")
    args.part_profile = profile
    if args.detector == "yolo" and args.weights is None:
        parser.error(
            f"Part profile {args.part!r} has no weights; pass --weights or edit "
            f"config/parts/{args.part}.json"
        )


def validate_inputs(parser, args):
    """File-existence checks; numeric checks stay in the CLI."""
    if not (args.foundationpose / "estimater.py").is_file():
        parser.error(f"Project FoundationPose source not found: {args.foundationpose}")
    if args.refine_backend == "tensorrt" and not args.refine_engine.expanduser().is_file():
        parser.error(
            f"FoundationPose TensorRT engine not found: {args.refine_engine}; use --refine-backend pytorch to fall back"
        )
    if args.detector == "roi-sam2":
        if args.target_roi is None and not getattr(args, "show", False):
            parser.error("Headless pipe mode needs --target-roi X0 Y0 X1 Y1 (normalized 0..1)")
        if args.target_roi is not None:
            x0, y0, x1, y1 = args.target_roi
            if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                parser.error("--target-roi must satisfy 0 <= X0 < X1 <= 1 and 0 <= Y0 < Y1 <= 1")
    if args.detector == "yolo" and args.weights.suffix.lower() != ".engine":
        parser.error(f"Pipe detector needs a TensorRT .engine: {args.weights}")
    if args.classifier is not None:
        if args.detector != "yolo":
            parser.error("--classifier requires --detector yolo")
        if args.classifier.suffix.lower() != ".engine":
            parser.error(f"ConvNeXt detector needs a TensorRT .engine: {args.classifier}")
        args.classifier_meta = args.classifier_meta or args.classifier.with_suffix(".json")
        if not args.classifier_meta.is_file():
            parser.error(f"ConvNeXt metadata not found: {args.classifier_meta}")
        try:
            classes = (
                (args.weights.parent.parent / "classes.txt")
                .read_text(encoding="utf-8")
                .splitlines()
            )
            classifier_classes = json.loads(args.classifier_meta.read_text(encoding="utf-8"))[
                "classes"
            ]
        except (OSError, ValueError, TypeError, KeyError) as exc:
            parser.error(f"无法加载模型类别：{exc}")
        if classes != classifier_classes:
            parser.error("YOLO 与 ConvNeXt 的类别名或顺序不一致")
        if not 0 <= args.class_id < len(classes) or args.class_name != classes[args.class_id]:
            parser.error("目标配置与模型类别不一致")
    if not 0 <= args.classifier_threshold <= 1:
        parser.error("--classifier-threshold must be between 0 and 1")
    if args.yolo_confidence < 0:
        parser.error("--yolo-confidence must be nonnegative")
    if args.edge_margin < 0:
        parser.error("--edge-margin must be nonnegative")
    if args.pipe_targets:
        paths = []
    else:
        paths = [args.mesh, args.geometry]
    if args.detector == "yolo":
        paths.append(args.weights)
    if args.classifier is not None:
        paths.append(args.classifier)
    for path in paths:
        if path is None or not path.is_file():
            parser.error(f"Input file not found: {path}")
    if not args.sam2_checkpoint.is_file():
        parser.error(f"SAM2 checkpoint not found: {args.sam2_checkpoint}")
    checkpoints = [args.sam2_checkpoint]
    if args.detector == "yolo":
        checkpoints.append(args.weights)
    lfs_header = b"version https://git-lfs.github.com/spec/v1"
    for path in checkpoints:
        with path.open("rb") as checkpoint:
            is_lfs_pointer = checkpoint.read(len(lfs_header)) == lfs_header
        if is_lfs_pointer:
            parser.error(
                f"Model weights not downloaded: {path} is a Git LFS pointer. "
                "Install git-lfs, then run 'git lfs install --local' and "
                "'git lfs pull' from the repository root."
            )
    if args.detector == "yolo":
        profile_weights = args.part_profile.get("weights")
        engine = args.weights.resolve()
        canonical = ROOT / "assets/weights/pipe_yolo/models/best_fp16.engine"
        expected = None
        if profile_weights and Path(profile_weights).resolve() == engine:
            expected = args.part_profile.get("engine_sha256")
        try:
            validate_engine(
                engine, expected_sha256=expected, require_manifest=engine == canonical.resolve()
            )
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    if args.output is not None and args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")


def bootstrap(args, root, scratch, *, pipe_target=None, previous=None):
    """Build the mesh, detector, estimator and session using temporary workspace."""
    import torch

    if previous is None:
        if args.refine_backend == "tensorrt":
            engine = args.refine_engine.expanduser().resolve()
            if not engine.is_file():
                raise FileNotFoundError(
                    f"FoundationPose TensorRT refiner engine not found: {engine}. "
                    "Build it on the target GPU with scripts/export_foundationpose_refine.py, "
                    "or pass --refine-backend pytorch."
                )
            os.environ["FDPOSE_REFINE_ENGINE"] = str(engine)
        else:
            os.environ.pop("FDPOSE_REFINE_ENGINE", None)
        sys.path.insert(0, str(args.foundationpose.resolve()))
        from estimater import FoundationPose, set_seed

        logging.getLogger().setLevel(logging.WARNING)
        set_seed(0)
    if not torch.cuda.is_available():
        raise RuntimeError("FoundationPose requires CUDA")
    if pipe_target is None:
        mesh = load_mesh_file(args.mesh, args.mesh_units)
    else:
        mesh = load_pipe_mesh(pipe_target)
        args.mesh, args.geometry = pipe_target.mesh, pipe_target.geometry
        args.mesh_units = pipe_target.units
    corners = np.asarray(list(product(*mesh.bounds.T)))
    if previous is not None:
        previous.detector.select_class(args.class_id, args.class_name)
        estimator = previous.estimator
        previous_mesh = Path(estimator.mesh_path) if estimator.mesh_path else None
        estimator.reset_object(
            model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh
        )
        if previous_mesh is not None and previous_mesh.parent == scratch:
            previous_mesh.unlink(missing_ok=True)
        session = TrackingSession(estimator, torch.cuda.synchronize)
        session.reset_after_stream_gap()
        return SimpleNamespace(
            mesh=mesh,
            corners=corners,
            detector=previous.detector,
            segmenter=previous.segmenter,
            estimator=estimator,
            session=session,
        )
    segmenter = Sam2Segmenter(args.sam2_checkpoint, root / "third_party/sam2")
    if args.detector == "roi-sam2":
        from fdpose_perception.adapters.pipe_roi import PipeRoiDetector

        detector = PipeRoiDetector(segmenter, args.target_roi)
    else:
        detector = TargetDetector(
            args.weights,
            args.class_id,
            args.class_name,
            classifier=args.classifier,
            classifier_meta=args.classifier_meta,
            classifier_threshold=args.classifier_threshold,
            yolo_confidence=args.yolo_confidence,
            edge_margin=args.edge_margin,
        )
    estimator = FoundationPose(
        model_pts=mesh.vertices,
        model_normals=mesh.vertex_normals,
        mesh=mesh,
        debug=0,
        debug_dir=str(scratch),
    )
    refiner = estimator.refiner
    if args.profile_tracking and not hasattr(refiner, "profile_tracking"):
        raise RuntimeError("Apply the FoundationPose tracking profiling patch first")
    if hasattr(refiner, "profile_tracking"):
        refiner.profile_tracking = args.profile_tracking
        refiner.clear_cuda_cache = args.refine_empty_cache
    elif not args.refine_empty_cache:
        raise RuntimeError("Apply the FoundationPose tracking profiling patch first")
    session = TrackingSession(estimator, torch.cuda.synchronize)
    return SimpleNamespace(
        mesh=mesh,
        corners=corners,
        detector=detector,
        segmenter=segmenter,
        estimator=estimator,
        session=session,
    )


def tracking_statistics(recorder):
    return {
        "statistics_sample_frames": len(recorder.times),
        "tracking_latency_p50_ms": float(np.median(recorder.times)) if recorder.times else None,
        "tracking_latency_p95_ms": float(np.percentile(recorder.times, 95))
        if recorder.times
        else None,
        "position_std_xyz_mm": (np.std(recorder.translations, axis=0) * 1000).tolist()
        if recorder.translations
        else None,
        "last_position_xyz_m": recorder.translations[-1].tolist()
        if recorder.translations
        else None,
    }


def build_summary(args, metadata, recorder, *, extra=None):
    summary = {
        "camera_serial": metadata["serial"],
        "camera_backend": "orbbec-ros",
        "camera_metadata": metadata,
        "resolution": metadata["rgb_resolution"],
        "initialization_mask": "SAM2.1_hiera_small",
        "part": args.part,
        "class_id": args.class_id if args.detector == "yolo" else None,
        "detector": args.detector,
        "target_roi": args.target_roi,
        "weights": str(args.weights) if args.weights else None,
        "class_name": args.class_name if args.detector == "yolo" else None,
        "mesh": str(args.mesh),
        "geometry": str(args.geometry),
        "mesh_units": args.mesh_units,
        "orientation_mode": args.orientation_mode,
        "axial_angle_observed": False if args.orientation_mode == "axis-stable" else None,
        "est_refine_iter": args.est_refine_iter,
        "refine_backend": args.refine_backend,
        "refine_engine": str(args.refine_engine) if args.refine_backend == "tensorrt" else None,
        "refine_empty_cache": args.refine_empty_cache,
        "detector_grace_s": args.detector_grace_s,
        "detector_check_period_s": args.detector_check_period,
        "register_ms": recorder.init_ms,
        "registrations": recorder.registrations,
        "tracked_poses": recorder.tracked_poses,
        "tracking_checks": recorder.checks,
        "tracking_recoveries": recorder.recoveries,
        "tracking_resets": recorder.resets,
        "tracking_fps": recorder.tracked_poses / recorder.duration
        if recorder.tracked_poses
        else None,
        "calibration_independently_validated": False,
        "pose_accuracy_validated": False,
    }
    if extra:
        summary.update(extra)
    return summary


def write_summary(output, summary):
    if output is not None:
        write_json(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


class LatestRgbPoseComposer:
    """Cache the pose layer and composite it onto each newest RGB frame."""

    def __init__(self):
        self._payload = None
        self._layer = None
        self._mask = None

    def _reset(self):
        self._payload = None
        self._layer = None
        self._mask = None

    def _rebuild(self, rgb, payload):
        bgr = np.zeros_like(rgb)
        bgr = draw_pose(
            np.asarray(payload["K"], dtype=float),
            cv2.cvtColor(bgr, cv2.COLOR_RGB2BGR),
            np.asarray(payload["cad_pose"], dtype=float),
            np.asarray(payload["target_pose"], dtype=float),
            np.asarray(payload["mesh_bounds"], dtype=float),
        )
        layer = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self._payload = payload
        self._layer = layer
        self._mask = np.any(layer != 0, axis=2)

    def __call__(self, rgb, overlay):
        """Return the newest RGB with the most recent pose layer."""
        if overlay is None:
            self._reset()
            return rgb
        if overlay.visible and isinstance(overlay.payload, dict):
            payload = overlay.payload
            try:
                if (
                    payload is not self._payload
                    or self._layer is None
                    or self._layer.shape != rgb.shape
                ):
                    self._rebuild(rgb, payload)
                if self._layer is None or self._mask is None:
                    return rgb
                output = np.array(rgb, copy=True)
                np.copyto(output, self._layer, where=self._mask[..., None])
                return output
            except Exception:
                self._reset()
                return rgb
        self._reset()
        layer = overlay.layer
        if isinstance(layer, tuple) and len(layer) == 2:
            mask, drawn = layer
            if (
                mask is not None
                and drawn is not None
                and mask.shape == rgb.shape[:2]
                and drawn.shape == rgb.shape
            ):
                output = np.array(rgb, copy=True)
                np.copyto(output, drawn, where=mask[..., None])
                return output
        return rgb


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser, ROOT)
    parser.add_argument("--list-targets", action="store_true", help="列出中文类别，不启动相机")
    parser.add_argument("--check", action="store_true", help="检查目标和输入文件，不启动相机")
    parser.add_argument(
        "--show", action="store_true", help="Show live RGB and pose overlays on the desktop"
    )
    parser.add_argument(
        "--select-pipe",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="8-class dropdown in the GUI; default on when --show uses the TensorRT engine",
    )
    parser.add_argument(
        "--ros-pose-topic", help="Publish target poses as geometry_msgs/PoseStamped"
    )
    parser.add_argument(
        "--ros-axis-pose-topic",
        help="Separate topic for axis-stable reference poses; roll is unobserved",
    )
    args = parser.parse_args(argv)
    catalog = ()
    if args.target is not None or args.list_targets:
        try:
            catalog = load_catalog(
                ROOT / "assets/weights/pipe_yolo/classes.txt", ROOT / "config/parts", ROOT
            )
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    if args.list_targets:
        print("\n".join(target.name for target in catalog))
        parser.exit()
    if args.target is not None:
        target = next((item for item in catalog if item.name == args.target), None)
        if target is None:
            parser.error(
                f"未知目标类别 {args.target!r}；可选：" + "、".join(item.name for item in catalog)
            )
        if args.class_id is not None and args.class_id != target.class_id:
            parser.error("--class-id 与 --target 不匹配")
        args.part = target.part
    if args.part is None:
        args.part = os.environ.get("FDPOSE_PART") or "dn110_u031"
    resolve_part(parser, args)
    args.pipe_targets = ()
    if args.ros_axis_pose_topic:
        if args.orientation_mode != "axis-stable" or not args.ros_axis_pose_topic.startswith("/"):
            parser.error(
                "--ros-axis-pose-topic needs --orientation-mode axis-stable and an absolute topic"
            )
        if args.ros_axis_pose_topic == args.ros_pose_topic:
            parser.error("Raw and axis-stable ROS topics must be different")
    if args.class_id < 0:
        parser.error("--class-id must be nonnegative")
    if args.frames < 0:
        parser.error("--frames must be nonnegative")
    if args.init_width <= 0:
        parser.error("--init-width must be positive")
    if args.est_refine_iter < 1:
        parser.error("--est-refine-iter must be positive")
    if not math.isfinite(args.detector_grace_s) or args.detector_grace_s < 0:
        parser.error("--detector-grace-s must be finite and nonnegative")
    if not math.isfinite(args.detector_check_period) or args.detector_check_period <= 0:
        parser.error("--detector-check-period must be finite and positive")
    if args.ros_pose_topic is not None and not args.ros_pose_topic.startswith("/"):
        parser.error("--ros-pose-topic must be an absolute ROS topic")
    if args.show and not os.environ.get("DISPLAY"):
        parser.error("--show needs a desktop display. Run from a desktop terminal.")
    if args.select_pipe is None:
        # The desktop GUI shows the 8-class dropdown by default; headless, roi-sam2 and
        # ROS publishing keep the single-target path unless --select-pipe is explicit.
        args.select_pipe = bool(
            args.show
            and args.detector == "yolo"
            and args.weights
            and args.weights.suffix.lower() == ".engine"
            and not (args.ros_pose_topic or args.ros_axis_pose_topic)
        )
    if args.select_pipe:
        if not args.show:
            parser.error("--select-pipe needs --show")
        if args.detector != "yolo" or not args.weights or args.weights.suffix.lower() != ".engine":
            parser.error("--select-pipe needs the 8-class TensorRT engine")
        if args.ros_pose_topic or args.ros_axis_pose_topic:
            parser.error(
                "--select-pipe does not publish ROS poses; use --no-select-pipe or drop the topic"
            )
        try:
            args.pipe_targets = catalog or load_catalog(
                ROOT / "assets/weights/pipe_yolo/classes.txt", ROOT / "config/parts", ROOT
            )
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        if not 0 <= args.class_id < len(args.pipe_targets):
            parser.error(f"--class-id must be 0-{len(args.pipe_targets) - 1} with --select-pipe")
    validate_inputs(parser, args)
    return args


def run_pose_session(
    args,
    model,
    cad_from_target,
    camera,
    live_preview,
    preview,
    stack,
    *,
    selection=None,
    overlay_state=None,
):
    target_name = getattr(args, "class_name", "dn110mm-U031")

    if overlay_state is not None:
        overlay_state.clear(
            f"{target_name} | 初始化 FoundationPose…" if selection is not None else "初始化 FoundationPose…"
        )

    def closed():
        return bool(
            preview
            and (preview.closed or (selection is not None and preview.selected() != selection))
        )

    def present(bgr, status):
        display_status = f"{target_name} | {status}" if selection is not None else status
        if overlay_state is not None:
            if overlay_state.pose_active():
                overlay_state.update(status=display_status, target=selection)
            else:
                layer = None
                if last_frame_rgb is not None and last_frame_rgb.shape == bgr.shape:
                    drawn = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    mask = np.any(drawn != last_frame_rgb, axis=2)
                    if mask.any():
                        layer = (mask, drawn)
                overlay_state.update(status=display_status, target=selection, layer=layer)
            return not closed()
        if selection is not None:
            return live_preview.present(bgr, f"{target_name} | {status}", target=selection)
        return preview.present(bgr, status) if preview else True

    K = camera.K
    frame_stamp_ns = None
    last_frame_rgb = None
    last_frame_stamp_ms = None
    pose_publisher = None
    axis_publisher = None
    if args.ros_pose_topic:
        frame_id = camera.metadata.get("frame_id", "camera_color_optical_frame")
        pose_publisher = PosePublisher(args.ros_pose_topic, frame_id)
        stack.callback(pose_publisher.close)

    if args.ros_axis_pose_topic:
        frame_id = camera.metadata.get("frame_id", "camera_color_optical_frame")
        axis_publisher = PosePublisher(
            args.ros_axis_pose_topic, frame_id, node_name="fdpose_axis_pose"
        )
        stack.callback(axis_publisher.close)

    stream_gap = [False]
    timeout_count = [0]

    def consume_stream_gap():
        gap = stream_gap[0]
        stream_gap[0] = False
        return gap

    def read_frame():
        nonlocal frame_stamp_ns, last_frame_rgb, last_frame_stamp_ms
        deadline = time.monotonic() + 60.0
        interrupted = False
        while True:
            try:
                frame = camera.read_frame()
                break
            except RGBDTimeout as exc:
                timeout_count[0] += 1
                interrupted = True
                if overlay_state is not None:
                    overlay_state.clear("Camera stream interrupted | waiting for synchronized RGB-D")
                print(
                    json.dumps(
                        {
                            "event": "rgbd_wait",
                            "reason": str(exc),
                            "timeout_count": timeout_count[0],
                        }
                    ),
                    flush=True,
                )
                if preview:
                    if live_preview:
                        live_preview.source = (0, 0)
                    blank = np.zeros(
                        (
                            camera.metadata["rgb_resolution"][1],
                            camera.metadata["rgb_resolution"][0],
                            3,
                        ),
                        dtype=np.uint8,
                    )
                    if not present(
                        blank,
                        "Camera stream interrupted | waiting for synchronized RGB-D | Q to quit",
                    ):
                        raise KeyboardInterrupt
                if time.monotonic() >= deadline:
                    raise RGBDTimeout(
                        "Camera stream did not recover within 60 s; check camera driver/USB. "
                        + str(exc)
                    ) from exc
        last_frame_rgb = frame[0]
        last_frame_stamp_ms = frame[3]
        if interrupted:
            stream_gap[0] = True
            print(
                json.dumps(
                    {
                        "event": "rgbd_stream_recovered",
                        "action": "reset_pose_before_reinitialization",
                    }
                ),
                flush=True,
            )
        if pose_publisher or axis_publisher:
            publisher = pose_publisher or axis_publisher
            frame_stamp_ns = camera.ros_stamp_ns() if camera.ros_stamp_ns else publisher.now_ns()
        if live_preview:
            live_preview.source = frame[2:4]
        return frame

    if args.detector == "roi-sam2" and model.detector.roi is None:
        from fdpose_perception.adapters.pipe_roi import choose_roi

        def selection_bgr():
            rgb = camera.read_frame()[0]
            return np.ascontiguousarray(rgb[:, :, ::-1])

        model.detector.roi = choose_roi(selection_bgr(), read_bgr=selection_bgr)
        args.target_roi = model.detector.roi

    publish = (
        (lambda target_pose: pose_publisher.publish(target_pose, frame_stamp_ns))
        if pose_publisher
        else None
    )
    publish_axis = (
        (lambda pose: axis_publisher.publish(pose, frame_stamp_ns)) if axis_publisher else None
    )
    recorder = Recorder(
        args.output,
        cad_from_target,
        publish=publish,
        orientation_mode=args.orientation_mode,
        publish_axis=publish_axis,
        class_name=args.class_name if args.detector == "yolo" else None,
    )

    def draw_output(bgr, cad_pose, target_pose):
        if args.orientation_mode == "axis-stable" and recorder.display_target_pose is not None:
            target_pose = recorder.display_target_pose
            cad_pose = target_pose @ np.linalg.inv(cad_from_target)
        if overlay_state is not None:
            overlay_state.update(
                target=selection,
                visible=True,
                layer=None,
                payload={
                    "K": np.asarray(K, dtype=float).copy(),
                    "cad_pose": np.asarray(cad_pose, dtype=float).copy(),
                    "target_pose": np.asarray(target_pose, dtype=float).copy(),
                    "mesh_bounds": np.asarray(model.mesh.bounds, dtype=float).copy(),
                    "frame_stamp_ms": last_frame_stamp_ms,
                },
            )
            return bgr
        return draw_pose(K, bgr, cad_pose, target_pose, model.mesh.bounds)

    def present_output(bgr, status):
        if args.orientation_mode == "axis-stable":
            status += " | Axis stable: axial angle UNOBSERVED"
        return present(bgr, status)

    print(
        json.dumps(
            {
                "event": "orientation_output",
                "mode": args.orientation_mode,
                "raw_field": "T_camera_target_m",
                "axis_stable_field": "T_camera_target_axis_stable_m"
                if args.orientation_mode == "axis-stable"
                else None,
                "axial_angle_observed": False if args.orientation_mode == "axis-stable" else None,
            }
        ),
        flush=True,
    )
    pipeline = PosePipeline(
        model.session,
        model.detector,
        model.segmenter.segment_box,
        model.corners,
        K,
        make_validate(model.corners, model.estimator, K),
        init_width=args.init_width,
        est_refine_iter=args.est_refine_iter,
        target_name=target_name,
        show_yolo_box=selection is not None,
        detector_grace_s=args.detector_grace_s if args.detector == "yolo" else 0,
        check_period_s=args.detector_check_period,
    )
    def emit_event(obj):
        if overlay_state is not None and obj.get("event") in {
            "tracking_lost",
            "tracking_reset_after_camera_gap",
            "registration_rejected",
        }:
            overlay_state.clear(obj.get("event", "FoundationPose pose unavailable"))
        print(
            json.dumps({"class_name": target_name, **obj} if selection is not None else obj),
            flush=True,
        )

    ui = SimpleNamespace(
        read_frame=read_frame,
        consume_stream_gap=consume_stream_gap,
        present=present_output,
        emit=emit_event,
        log=lambda msg: print(msg, flush=True),
        draw=draw_output,
        interactive=bool(preview),
        profile_tracking=args.profile_tracking,
        closed=closed,
    )
    pipeline.run(
        ui, recorder, args.frames, warmup_frames=12 if selection is None or selection[0] == 0 else 0
    )
    extra = {"rgbd_timeout_events": timeout_count[0]}
    if selection is not None:
        extra["selection_revision"] = selection[0]
    extra.update(tracking_statistics(recorder))
    if args.profile_tracking:
        import torch

        extra["tracking_stage_timing_ms"] = {
            name: {
                "samples": len(values),
                "p50": float(np.median(values)),
                "p95": float(np.percentile(values, 95)),
                "max": max(values),
            }
            for name, values in sorted(recorder.stage_times_ms.items())
        }
        extra["torch_cuda_peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
        extra["torch_cuda_peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
    if live_preview:
        extra.update(live_preview.measurements())
    if camera.receive_age_samples is not None:
        extra["preview_receive_age_ms"] = _ring_stats(camera.receive_age_samples())
    write_summary(args.output, build_summary(args, camera.metadata, recorder, extra=extra))


def main():
    args = parse_args()
    if args.check:
        print(
            json.dumps(
                {"class_name": args.class_name, "class_id": args.class_id}, ensure_ascii=False
            )
        )
        return
    # Tighten GIL handoff between tracking, ROS receiver and preview threads.
    sys.setswitchinterval(0.001)
    with ExitStack() as stack:
        from fdpose_perception.orbbec_ros import open_orbbec_ros

        scratch = Path(
            stack.enter_context(
                TemporaryDirectory(prefix="pose-", dir=os.environ.get("FDPOSE_RUN_TMP") or None)
            )
        ).resolve()
        previous_tmp = os.environ.get("FDONPOSE_TMP")
        if previous_tmp is None:
            stack.callback(os.environ.pop, "FDONPOSE_TMP", None)
        else:
            stack.callback(os.environ.__setitem__, "FDONPOSE_TMP", previous_tmp)
        os.environ["FDONPOSE_TMP"] = str(scratch)

        camera = stack.enter_context(open_orbbec_ros(args.serial, args.camera_namespace))
        live_preview, preview = make_preview(
            camera.metadata["camera"],
            show=args.show,
            spawned=True,
            names=tuple(t.name for t in args.pipe_targets),
            initial_class=args.class_id,
            frame_shape=(
                camera.metadata["rgb_resolution"][1],
                camera.metadata["rgb_resolution"][0],
                3,
            ),
        )
        if preview:
            stack.callback(preview.close)
        overlay_state = PreviewOverlayState() if live_preview is not None else None
        if live_preview is not None and camera.latest_color is not None:
            preview_worker = CameraPreviewWorker(
                camera,
                live_preview,
                overlay_state,
                target_provider=live_preview.selected,
                compose=LatestRgbPoseComposer(),
                fps=60,
            ).start()
            stack.callback(preview_worker.close)
        print(json.dumps(camera.metadata), flush=True)
        if args.output is not None:
            args.output.mkdir(parents=True, exist_ok=False)
        if not args.pipe_targets:
            if overlay_state is not None:
                overlay_state.clear(f"{args.class_name or args.part} | 正在加载模型…")
            cad_from_target = load_cad_from_target(args.geometry)
            model = bootstrap(args, ROOT, scratch)
            run_pose_session(
                args,
                model,
                cad_from_target,
                camera,
                live_preview,
                preview,
                stack,
                overlay_state=overlay_state,
            )
            return

        switches = None
        if args.output is not None:
            switches = stack.enter_context(
                (args.output / "target_switches.jsonl").open("x", encoding="utf-8")
            )
        model = None
        while not preview.closed:
            selection = preview.selected()
            revision, class_id = selection
            target = args.pipe_targets[class_id]
            active = argparse.Namespace(**vars(args))
            active.part = target.part
            active.class_id, active.class_name = target.class_id, target.name
            active.mesh, active.geometry = target.mesh, target.geometry
            active.mesh_units = target.units
            event = {
                "event": "pipe_selected",
                "revision": revision,
                "class_id": target.class_id,
                "class_name": target.name,
                "part": target.part,
                "mesh": str(target.mesh),
                "mesh_units": target.units,
            }
            if switches is not None:
                active.output = args.output / f"{revision:03d}-{target.part}"
                active.output.mkdir()
                event["output"] = str(active.output)
                switches.write(json.dumps(event, ensure_ascii=False) + "\n")
                switches.flush()
            print(json.dumps(event, ensure_ascii=False), flush=True)
            if overlay_state is not None:
                overlay_state.clear(f"{target.name} | 正在加载模型…")
            model = bootstrap(active, ROOT, scratch, pipe_target=target, previous=model)
            cad_from_target = load_cad_from_target(active.geometry)
            run_pose_session(
                active,
                model,
                cad_from_target,
                camera,
                live_preview,
                preview,
                stack,
                selection=selection,
                overlay_state=overlay_state,
            )
            if preview.selected() == selection:
                break


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(json.dumps({"event": "keyboard_interrupt"}), flush=True)
        raise SystemExit(130)
