#!/usr/bin/env python3
"""YOLO11 RGB-D viewer with RGB-aligned depth and optical-frame centres."""

import argparse
import ast
from contextlib import ExitStack
import csv
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time

import cv2
import numpy as np
from depth_coordinates import add_center_coordinates

MODEL_DIR = Path(__file__).resolve().parents[2] / "assets/weights/pipe_yolo/models"
ENGINE = MODEL_DIR / "best_fp16.engine"
CAMERA_PROFILES = {"1280x720@30": (1280, 720, 30), "848x480@60": (848, 480, 60)}


class Detector:
    def __init__(self, model, threads=4):
        if Path(model).suffix.lower() == ".engine":
            from fdpose_perception.adapters.pipe_trt_session import TensorRTSession
            from fdpose_perception.parts import validate_engine

            validate_engine(model, require_manifest=Path(model).resolve() == ENGINE.resolve())
            self.session = TensorRTSession(model, classes=MODEL_DIR.parent / "classes.txt")
            self.provider = "TensorRT-CUDA"
        else:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            self.session = ort.InferenceSession(
                str(model), sess_options=options, providers=["CPUExecutionProvider"]
            )
            self.provider = "CPUExecutionProvider"
        print("Inference backend:", self.provider, "| model:", model, flush=True)
        self.input = self.session.get_inputs()[0]
        if self.input.shape != [1, 3, 640, 640] or self.input.type != "tensor(float)":
            raise ValueError("Expected FP32 model input [1,3,640,640]")
        names = ast.literal_eval(self.session.get_modelmeta().custom_metadata_map["names"])
        self.names = [names[i] for i in range(len(names))] if isinstance(names, dict) else names

    def close(self):
        close = getattr(self.session, "close", None)
        if close is not None:
            close()

    def predict(self, frame, conf=0.6, iou=0.45):
        h, w = frame.shape[:2]
        scale = min(640 / w, 640 / h)
        nw, nh = round(w * scale), round(h * scale)
        dw, dh = (640 - nw) / 2, (640 - nh) / 2
        image = cv2.copyMakeBorder(
            cv2.resize(frame, (nw, nh)),
            round(dh - 0.1),
            round(dh + 0.1),
            round(dw - 0.1),
            round(dw + 0.1),
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
        tensor = (
            np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
        )
        started = time.perf_counter()
        raw = self.session.run(None, {self.input.name: tensor})[0]
        ms = (time.perf_counter() - started) * 1000
        if raw.shape != (1, 4 + len(self.names), 8400):
            raise ValueError(f"Unexpected model output shape {raw.shape}")
        pred = raw[0].T
        cls = pred[:, 4:].argmax(1)
        scores = pred[np.arange(len(pred)), 4 + cls]
        valid = np.isfinite(pred).all(1) & (scores > conf)
        pred, cls, scores = pred[valid], cls[valid], scores[valid]
        # Bound work for noisy frames; YOLO11's scores already include sigmoid.
        order = np.argsort(-scores, kind="stable")[:30000]
        pred, cls, scores = pred[order], cls[order], scores[order]
        boxes = np.c_[pred[:, :2] - pred[:, 2:4] / 2, pred[:, :2] + pred[:, 2:4] / 2]
        keep = []
        for c in np.unique(cls):
            ids = np.flatnonzero(cls == c)
            while len(ids):
                i = ids[0]
                keep.append(int(i))
                rest = ids[1:]
                if not len(rest):
                    break
                lo = np.maximum(boxes[i, :2], boxes[rest, :2])
                hi = np.minimum(boxes[i, 2:], boxes[rest, 2:])
                inter = np.maximum(hi - lo, 0).prod(1)
                area = np.maximum(boxes[rest, 2:] - boxes[rest, :2], 0).prod(1)
                one = np.maximum(boxes[i, 2:] - boxes[i, :2], 0).prod()
                ids = rest[inter / np.maximum(area + one - inter, 1e-9) <= iou]
        detections = []
        for i in sorted(keep, key=lambda x: -float(scores[x]))[:300]:
            b = (boxes[i] - [dw, dh, dw, dh]) / scale
            b[[0, 2]] = np.clip(b[[0, 2]], 0, w)
            b[[1, 3]] = np.clip(b[[1, 3]], 0, h)
            if b[2] <= b[0] or b[3] <= b[1]:
                continue
            detections.append(
                {
                    "class_id": int(cls[i]),
                    "class_name": self.names[int(cls[i])],
                    "confidence": float(scores[i]),
                    "xyxy": b.tolist(),
                }
            )
        return detections, ms


def list_devices():
    import pyorbbecsdk as ob

    ob.Context.set_logger_to_file(ob.OBLogLevel.NONE, "")
    context = ob.Context()
    devices = context.query_devices()
    result = []
    for i in range(devices.get_count()):
        device = devices.get_device_by_index(i)
        info = device.get_device_info()
        result.append((device, {"name": info.get_name(), "serial": info.get_serial_number()}))
    return ob, context, result


def camera_frames(serial, color_only=False, max_sync_skew_ms=50, profile_name="1280x720@30"):
    ob, context, devices = list_devices()
    candidates = [
        (dev, info)
        for dev, info in devices
        if info["name"].lower().replace(" ", "").endswith("335l")
        and (not serial or serial == info["serial"])
    ]
    if len(candidates) != 1:
        raise RuntimeError(
            "Cannot uniquely select head 335L. Run --list-cameras, then --serial SERIAL. "
            + json.dumps([info for _, info in devices])
        )
    device, info = candidates[0]
    print("Selected camera:", info, flush=True)
    width, height, fps = CAMERA_PROFILES[profile_name]
    require_exact_profile = fps == 60
    pipeline = ob.Pipeline(device)
    config = ob.Config()
    color_profiles = pipeline.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR)
    color_profile = None
    for fmt in (ob.OBFormat.MJPG, ob.OBFormat.RGB, ob.OBFormat.YUYV):
        try:
            color_profile = color_profiles.get_video_stream_profile(width, height, fmt, fps)
            break
        except Exception:
            continue
    if color_profile is None:
        if require_exact_profile:
            raise RuntimeError(f"Camera does not provide a supported {profile_name} RGB format")
        color_profile = color_profiles.get_default_video_stream_profile()
    print("RGB profile:", color_profile, flush=True)
    config.enable_stream(color_profile)
    align = None
    if not color_only:
        depth_profiles = pipeline.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR)
        try:
            depth_profile = depth_profiles.get_video_stream_profile(
                width, height, ob.OBFormat.Y16, fps
            )
        except Exception as exc:
            if require_exact_profile:
                raise RuntimeError(f"Camera does not provide {profile_name} Y16 depth") from exc
            depth_profile = depth_profiles.get_default_video_stream_profile()
        config.enable_stream(depth_profile)
        config.set_frame_aggregate_output_mode(ob.OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
        pipeline.enable_frame_sync()
        align = ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM)
        align.set_match_target_resolution(True)
        print(
            "Depth profile:",
            depth_profile,
            "; software Depth->Color alignment; frame sync enabled",
            flush=True,
        )
    started = False
    calibration = None
    try:
        pipeline.start(config)
        started = True
        missed = 0
        while True:
            frames = pipeline.wait_for_frames(1000)
            f = frames.get_color_frame() if frames else None
            depth_frame = frames.get_depth_frame() if frames and not color_only else None
            if f is None or (not color_only and depth_frame is None):
                missed += 1
                if missed >= 10:
                    raise RuntimeError(
                        "No complete RGB-D frames for 10 seconds; check USB, permissions and camera ownership. --color-only is available for RGB diagnostics."
                    )
                continue

            def timestamp_ms(frame):
                return (
                    float(frame.get_timestamp_us()) / 1000
                    if hasattr(frame, "get_timestamp_us")
                    else float(frame.get_timestamp())
                )

            color_time = timestamp_ms(f)
            depth_time = timestamp_ms(depth_frame) if depth_frame is not None else None
            if depth_time is not None and abs(color_time - depth_time) > max_sync_skew_ms:
                missed += 1
                if missed >= 10:
                    raise RuntimeError(
                        "Repeated RGB/depth timestamp mismatch; reliable 3D output disabled. Check frame synchronization."
                    )
                continue
            if align is not None:
                processed = align.process(frames)
                if processed is None:
                    missed += 1
                    if missed >= 10:
                        raise RuntimeError("Repeated Depth->Color alignment failures")
                    continue
                frames = processed.as_frame_set()
                f = frames.get_color_frame()
                depth_frame = frames.get_depth_frame()
                if f is None or depth_frame is None:
                    missed += 1
                    if missed >= 10:
                        raise RuntimeError("Aligned frames do not contain both RGB and depth")
                    continue
            missed = 0
            w, h = f.get_width(), f.get_height()
            data = np.frombuffer(f.get_data(), dtype=np.uint8)
            fmt = f.get_format()
            if fmt == ob.OBFormat.MJPG:
                image = cv2.imdecode(data, cv2.IMREAD_COLOR)
            elif fmt == ob.OBFormat.RGB:
                image = cv2.cvtColor(data.reshape(h, w, 3), cv2.COLOR_RGB2BGR)
            elif fmt == ob.OBFormat.BGR:
                image = data.reshape(h, w, 3).copy()
            elif fmt == ob.OBFormat.YUYV:
                image = cv2.cvtColor(data.reshape(h, w, 2), cv2.COLOR_YUV2BGR_YUY2)
            else:
                raise RuntimeError(f"Unsupported color format: {fmt}; select MJPG/RGB/YUYV profile")
            if image is None:
                raise RuntimeError("Invalid camera color frame")
            depth_mm = None
            if depth_frame is not None:
                if (depth_frame.get_height(), depth_frame.get_width()) != (h, w):
                    raise RuntimeError(
                        "Aligned depth does not match RGB dimensions; refusing resized-depth XYZ"
                    )
                if depth_frame.get_format() != ob.OBFormat.Y16:
                    raise RuntimeError("Expected Y16 aligned depth")
                scale = float(depth_frame.get_depth_scale())
                if not np.isfinite(scale) or scale <= 0:
                    raise RuntimeError("Invalid camera depth unit scale")
                depth_mm = (
                    np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
                    .reshape(h, w)
                    .astype(np.float32)
                    * scale
                )
                if calibration is None:
                    color_profile = f.get_stream_profile().as_video_stream_profile()
                    intr = color_profile.get_intrinsic()
                    dist = color_profile.get_distortion()
                    calibration = {
                        "width": int(intr.width),
                        "height": int(intr.height),
                        "fx": float(intr.fx),
                        "fy": float(intr.fy),
                        "cx": float(intr.cx),
                        "cy": float(intr.cy),
                        "distortion_model": str(dist.model),
                        "distortion": [
                            float(getattr(dist, k))
                            for k in ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")
                        ],
                        "depth_units": "mm",
                        "coordinate_frame": "color_camera_optical",
                        "camera_name": info["name"],
                        "camera_serial": info["serial"],
                        "alignment": "SDK software Depth->Color",
                    }
                    if (calibration["width"], calibration["height"]) != (w, h):
                        raise RuntimeError("RGB intrinsics dimensions do not match color frames")
                    print("RGB calibration:", json.dumps(calibration), flush=True)
            yield {
                "image": image,
                "depth_mm": depth_mm,
                "calibration": calibration,
                "color_timestamp_ms": color_time,
                "depth_timestamp_ms": depth_time,
                "camera_serial": info["serial"],
            }
    finally:
        if started:
            pipeline.stop()


class DesktopPreview:
    title = "fdpose YOLO RGB-D | Q or Esc to quit"

    def __init__(self):
        cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.title, 1280, 720)

    def show(self, frame):
        cv2.imshow(self.title, frame)
        return self.is_open()

    def is_open(self, delay=1):
        key = cv2.waitKey(delay) & 0xFF
        try:
            visible = cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:
            return False
        return visible and key not in (ord("q"), ord("Q"), 27)

    def close(self):
        try:
            cv2.destroyWindow(self.title)
        except cv2.error:
            pass  # The user may already have closed the window.


def center_panel(image, detections):
    """Use a side panel so XYZ labels do not overlap densely packed pipe boxes."""
    shown = detections[:20]
    h, w = image.shape[:2]
    panel_width = 640
    canvas = np.full((max(h, 90 + len(shown) * 72), w + panel_width, 3), 24, np.uint8)
    canvas[:h, :w] = image

    def text(s, y, color=(235, 235, 235), scale=0.5):
        cv2.putText(canvas, s, (w + 12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    text("CENTERS | color camera optical frame", 25, scale=0.6)
    text("UV: pixels | XYZ: mm (+X right, +Y down, +Z forward)", 47, scale=0.46)
    for i, d in enumerate(shown):
        y = 76 + i * 72
        u, v = d["center_uv_px"]
        xyz = d["xyz_camera_mm"]
        text(
            f"#{d['detection_index']} {d['class_name']} ({d['confidence']:.2f})",
            y,
            (0, 210, 255),
            0.55,
        )
        text(f"UV = ({u:.1f}, {v:.1f}) px", y + 20)
        if xyz:
            text(
                f"XYZ = ({xyz[0]:.1f}, {xyz[1]:.1f}, {xyz[2]:.1f}) mm", y + 40, (90, 245, 130), 0.52
            )
        else:
            text("DEPTH INVALID: " + d["depth_status"], y + 40, (100, 150, 255), 0.46)
    if len(detections) > 20:
        text("More detections available in JSON / CSV", canvas.shape[0] - 10)
    return canvas


def preview_frame(image, detections, provider, fps, inference_ms):
    annotated = image.copy()
    for detection in detections:
        x0, y0, x1, y1 = np.rint(detection["xyxy"]).astype(int)
        color = (0, 210, 255)
        cv2.rectangle(annotated, (x0, y0), (x1, y1), color, 2)
        label = f"{detection['class_name']} {detection['confidence']:.2f}"
        cv2.putText(
            annotated,
            label,
            (max(0, x0), max(15, y0 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
        u, v = detection["center_uv_px"]
        point = int(round(u)), int(round(v))
        cv2.drawMarker(annotated, point, (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
        marker = f"#{detection['detection_index']}"
        marker_pos = (
            max(0, min(point[0] + 9, annotated.shape[1] - 50)),
            max(16, min(point[1] + 16, annotated.shape[0] - 6)),
        )
        cv2.putText(
            annotated, marker, marker_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA
        )
        cv2.putText(
            annotated,
            marker,
            marker_pos,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    status = f"{provider} | {fps:.1f} FPS | infer {inference_ms:.1f} ms | {len(detections)} objects"
    cv2.putText(annotated, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return center_panel(annotated, detections)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, default=ENGINE if ENGINE.is_file() else MODEL_DIR / "best_fp32.onnx"
    )
    parser.add_argument("--list-cameras", action="store_true")
    parser.add_argument(
        "--serial",
        default=os.environ.get("ORBBEC_SERIAL"),
        help="select a camera when multiple Gemini 335L devices are connected",
    )
    parser.add_argument(
        "--profile",
        choices=tuple(CAMERA_PROFILES),
        default="1280x720@30",
        help="848x480@60 requires an exact camera profile",
    )
    parser.add_argument("--image", type=Path, help="offline image check; does not open camera")
    parser.add_argument(
        "--color-only",
        action="store_true",
        help="disable depth for RGB diagnostics; XYZ will be null",
    )
    parser.add_argument(
        "--depth-npy",
        type=Path,
        help="offline aligned depth in millimetres; requires --image and --intrinsics",
    )
    parser.add_argument(
        "--intrinsics", type=Path, help="RGB calibration JSON for offline RGB-D image"
    )
    parser.add_argument(
        "--depth-radius", type=int, default=5, help="center sampling radius in pixels"
    )
    parser.add_argument("--min-depth-mm", type=float, default=100)
    parser.add_argument("--max-depth-mm", type=float, default=6000)
    parser.add_argument("--min-depth-samples", type=int, default=9)
    parser.add_argument("--min-depth-valid-ratio", type=float, default=0.3)
    parser.add_argument("--max-depth-spread-mm", type=float, default=80)
    parser.add_argument("--max-sync-skew-ms", type=float, default=50)
    parser.add_argument(
        "--print-every",
        type=int,
        default=10,
        help="print detection centers every N frames and on the first frame",
    )
    parser.add_argument("--conf", type=float, default=0.6)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--headless", action="store_true", help="run without a desktop window")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        help="export detection JSONL, CSV, calibration and summary to a new run subdirectory",
    )
    args = parser.parse_args(argv)
    if (
        not (args.headless or args.list_cameras)
        and sys.platform.startswith("linux")
        and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    ):
        parser.error("desktop display unavailable; use --headless for terminal-only output")
    if not (0 < args.conf < 1 and 0 < args.iou < 1 and args.threads > 0 and args.max_frames >= 0):
        parser.error("invalid parameter range")
    if not (
        args.depth_radius >= 0
        and 0 < args.min_depth_mm < args.max_depth_mm
        and args.min_depth_samples > 0
        and 0 < args.min_depth_valid_ratio <= 1
        and args.max_depth_spread_mm > 0
        and args.max_sync_skew_ms >= 0
        and args.print_every > 0
    ):
        parser.error("invalid depth or print parameter")
    if bool(args.depth_npy) != bool(args.intrinsics) or (args.depth_npy and not args.image):
        parser.error("--depth-npy and --intrinsics must be used together with --image")
    if args.color_only and args.depth_npy:
        parser.error("--color-only cannot be combined with offline depth")
    if args.model.suffix.lower() not in {".onnx", ".engine"}:
        parser.error("--model requires an ONNX file or a TensorRT engine")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.list_cameras:
        _, context, devices = list_devices()
        print(json.dumps([info for _, info in devices], indent=2))
        return

    model = Detector(args.model, args.threads)
    start = time.perf_counter()
    count = 0
    inference_total_ms = 0.0
    output = None
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())

    with ExitStack() as stack:
        stack.callback(model.close)
        desktop = None
        if not args.headless:
            desktop = DesktopPreview()
            stack.callback(desktop.close)
        if args.image:
            image = cv2.imread(str(args.image))
            if image is None:
                raise RuntimeError(f"Cannot read {args.image}")
            depth = np.load(args.depth_npy, allow_pickle=False) if args.depth_npy else None
            calibration = (
                json.loads(args.intrinsics.read_text(encoding="utf-8")) if args.intrinsics else None
            )
            if depth is not None and depth.shape != image.shape[:2]:
                raise RuntimeError("Offline depth must already be aligned to RGB; shape mismatch")
            frames = iter([{"image": image, "depth_mm": depth, "calibration": calibration}])
        else:
            frames = camera_frames(
                args.serial, args.color_only, args.max_sync_skew_ms, args.profile
            )
            stack.callback(frames.close)
        if args.output is not None:
            run_name = time.strftime("%Y%m%d_%H%M%S") + f"_{time.time_ns() % 1000000000:09d}"
            output = args.output / run_name
            output.mkdir(parents=True, exist_ok=False)
            log = stack.enter_context((output / "detections.jsonl").open("x", encoding="utf-8"))
            csv_file = stack.enter_context(
                (output / "centers.csv").open("x", newline="", encoding="utf-8-sig")
            )
            writer = csv.writer(csv_file)
            writer.writerow(
                [
                    "frame",
                    "time_unix",
                    "detection_index",
                    "class_id",
                    "class_name",
                    "confidence",
                    "u_px",
                    "v_px",
                    "x_mm",
                    "y_mm",
                    "z_mm",
                    "depth_status",
                    "valid_samples",
                    "valid_ratio",
                    "depth_spread_p90_p10_mm",
                    "camera_serial",
                    "color_timestamp_ms",
                    "depth_timestamp_ms",
                ]
            )
        saved_calibration = False
        try:
            for packet in frames:
                if stop.is_set():
                    break
                image = packet["image"]
                depth, calibration = packet.get("depth_mm"), packet.get("calibration")
                if output is not None and calibration is not None and not saved_calibration:
                    (output / "camera_parameters.json").write_text(
                        json.dumps(calibration, indent=2), encoding="utf-8"
                    )
                    saved_calibration = True
                detections, ms = model.predict(image, args.conf, args.iou)
                inference_total_ms += ms
                count += 1
                for i, detection in enumerate(detections, 1):
                    add_center_coordinates(
                        detection,
                        image.shape,
                        depth,
                        calibration,
                        args.depth_radius,
                        args.min_depth_mm,
                        args.max_depth_mm,
                        args.min_depth_samples,
                        args.min_depth_valid_ratio,
                        args.max_depth_spread_mm,
                    )
                    detection["detection_index"] = i
                result = {
                    "frame": count,
                    "time_unix": time.time(),
                    "image_width": image.shape[1],
                    "image_height": image.shape[0],
                    "inference_ms": ms,
                    "detections": detections,
                    "coordinate_frame": "color_camera_optical",
                    "xyz_units": "mm",
                    "pixel_units": "px",
                    "depth_aligned_to_color": depth is not None,
                    "camera_serial": packet.get("camera_serial"),
                    "color_timestamp_ms": packet.get("color_timestamp_ms"),
                    "depth_timestamp_ms": packet.get("depth_timestamp_ms"),
                    "provider": model.provider,
                }
                if output is not None:
                    for detection in detections:
                        u, v = detection["center_uv_px"]
                        xyz = detection["xyz_camera_mm"] or ["", "", ""]
                        writer.writerow(
                            [
                                count,
                                result["time_unix"],
                                detection["detection_index"],
                                detection["class_id"],
                                detection["class_name"],
                                detection["confidence"],
                                u,
                                v,
                                *xyz,
                                detection["depth_status"],
                                detection["depth_valid_samples"],
                                detection["depth_valid_ratio"],
                                detection["depth_spread_p90_p10_mm"],
                                result["camera_serial"],
                                result["color_timestamp_ms"],
                                result["depth_timestamp_ms"],
                            ]
                        )
                    log.write(json.dumps(result, allow_nan=False) + "\n")
                    log.flush()
                    csv_file.flush()
                fps = count / max(time.perf_counter() - start, 1e-9)
                if desktop:
                    canvas = preview_frame(image, detections, model.provider, fps, ms)
                    if not desktop.show(canvas):
                        stop.set()
                if count == 1 or count % 30 == 0:
                    print(
                        f"frame={count} objects={len(detections)} inference={ms:.1f}ms FPS={fps:.1f}",
                        flush=True,
                    )
                if count == 1 or count % args.print_every == 0:
                    for detection in detections:
                        print(
                            f"  #{detection['detection_index']} {detection['class_name']} "
                            f"UV={detection['center_uv_px']} XYZ_mm={detection['xyz_camera_mm']} "
                            f"status={detection['depth_status']}",
                            flush=True,
                        )
                if args.max_frames and count >= args.max_frames:
                    break
            if not count:
                raise RuntimeError("No frames processed")
            if args.image and desktop:
                while not stop.is_set() and desktop.is_open(50):
                    pass
        finally:
            summary = {
                "frames": count,
                "mean_inference_ms": inference_total_ms / count if count else None,
                "elapsed_seconds": time.perf_counter() - start,
                "provider": model.provider,
                "coordinate_frame": "color_camera_optical",
                "xyz_units": "mm",
                "depth_enabled": not args.color_only and not (args.image and not args.depth_npy),
                "depth_sampling": {
                    "radius_px": args.depth_radius,
                    "min_mm": args.min_depth_mm,
                    "max_mm": args.max_depth_mm,
                    "min_samples": args.min_depth_samples,
                    "min_valid_ratio": args.min_depth_valid_ratio,
                    "max_spread_mm": args.max_depth_spread_mm,
                },
            }
            print(json.dumps(summary), flush=True)
            if output is not None:
                (output / "summary.json").write_text(
                    json.dumps(summary, indent=2), encoding="utf-8"
                )
                print("Output:", output, flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"ERROR: {exc}") from None
