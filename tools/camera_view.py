#!/usr/bin/env python3
"""Preview and capture synchronized Orbbec Gemini RGB-D frames through ROS 2.

The script can launch the Orbbec driver itself, or attach to an already-running
driver. It does not start or control the robot arm.
"""

from __future__ import annotations

import runlog

import argparse
from collections import deque
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


MAX_PAIR_DELTA_NS = 15_000_000
DEPTH_SCALE_M = 0.001  # Orbbec 16UC1 depth is published in millimeters.


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--serial",
        default=os.environ.get("ORBBEC_SERIAL"),
        help="Orbbec camera serial number (or set ORBBEC_SERIAL).",
    )
    parser.add_argument(
        "--camera-name", default="gemini",
        help="ROS camera namespace/name; default: gemini.",
    )
    parser.add_argument(
        "--launch-file", default="gemini_330_series.launch.py",
        help="Orbbec ROS 2 launch file.",
    )
    parser.add_argument("--width", type=int, default=640, help="RGB/depth width.")
    parser.add_argument("--height", type=int, default=480, help="RGB/depth height.")
    parser.add_argument("--fps", type=int, default=30, help="RGB/depth frame rate.")
    parser.add_argument(
        "--crop", nargs=4, type=int, metavar=("X", "Y", "W", "H"), default=None,
        help="crop RGB/depth before display and saving; coordinates use the raw frame",
    )
    parser.add_argument(
        "--no-launch-driver", action="store_true",
        help="Attach to an Orbbec driver that is already running.",
    )
    parser.add_argument(
        "--headless", action="store_true",
        help="Do not open preview windows; use Ctrl-C to stop.",
    )
    parser.add_argument(
        "--save-dir", type=Path, default=Path(__file__).resolve().parents[1] / "camera_captures",
        help="Directory for saved RGB/depth frames and camera metadata.",
    )
    parser.add_argument(
        "--save-every-frame", action="store_true",
        help="Save every synchronized frame (otherwise press S in the preview).",
    )
    parser.add_argument(
        "--max-frames", type=int, default=0,
        help="Stop after this many synchronized frames; 0 means unlimited.",
    )
    parser.add_argument(
        "--pair-timeout", type=float, default=10.0,
        help="Maximum wait for the next synchronized RGB-D pair, in seconds.",
    )
    args = parser.parse_args(argv)

    if not args.serial or not args.serial.strip():
        parser.error("Provide --serial or set ORBBEC_SERIAL.")
    if not args.camera_name or "/" in args.camera_name.strip("/"):
        parser.error("--camera-name must be a single ROS namespace name, e.g. gemini.")
    if min(args.width, args.height, args.fps) <= 0:
        parser.error("--width, --height, and --fps must be positive.")
    if args.max_frames < 0 or args.pair_timeout <= 0:
        parser.error("--max-frames must be non-negative and --pair-timeout positive.")
    return args


def _stamp_ns(msg):
    stamp = msg.header.stamp
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def _image_array(message, dtype, channels):
    import numpy as np

    dtype = np.dtype(dtype)
    row_bytes = message.width * channels * dtype.itemsize
    if message.step < row_bytes or len(message.data) != message.step * message.height:
        raise RuntimeError(
            f"Invalid image stride/payload: {message.encoding}, "
            f"{message.width}x{message.height}, step={message.step}"
        )
    rows = np.frombuffer(message.data, dtype=np.uint8).reshape(message.height, message.step)
    shape = (
        (message.height, message.width, channels)
        if channels > 1 else (message.height, message.width)
    )
    return np.ascontiguousarray(rows[:, :row_bytes]).view(dtype).reshape(shape)


def _decode_rgb(message):
    import cv2

    if message.encoding == "rgb8":
        return _image_array(message, "uint8", 3)
    if message.encoding == "bgr8":
        bgr = _image_array(message, "uint8", 3)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    raise RuntimeError(f"Unsupported color encoding: {message.encoding}; expected rgb8/bgr8")


def _decode_depth_m(message):
    import numpy as np

    if message.encoding != "16UC1":
        raise RuntimeError(
            f"Unsupported depth encoding: {message.encoding}; expected 16UC1"
        )
    dtype = ">u2" if message.is_bigendian else "<u2"
    depth_mm = _image_array(message, dtype, 1)
    return depth_mm.astype(np.float32) * DEPTH_SCALE_M


class RGBDPairBuffer:
    """Pair each new color frame with a new depth frame within 15 ms."""

    def __init__(self):
        self.images = {"color": deque(maxlen=12), "depth": deque(maxlen=12)}
        self.infos = {}
        self.last_stamps = (0, 0)
        self.received = {"color": 0, "depth": 0}

    def push_image(self, kind, msg):
        self.images[kind].append(msg)
        self.received[kind] += 1

    def push_info(self, kind, msg):
        self.infos[kind] = msg

    def pop(self):
        if len(self.infos) != 2:
            return None
        candidates = []
        for color in self.images["color"]:
            cs = _stamp_ns(color)
            if cs <= self.last_stamps[0]:
                continue
            for depth in self.images["depth"]:
                ds = _stamp_ns(depth)
                if ds > self.last_stamps[1] and abs(cs - ds) <= MAX_PAIR_DELTA_NS:
                    candidates.append((cs, ds, color, depth))
        if not candidates:
            return None

        cs, ds, color, depth = max(
            candidates, key=lambda row: (min(row[0], row[1]), -abs(row[0] - row[1]))
        )
        self.last_stamps = (cs, ds)
        for kind, stamp in zip(("color", "depth"), self.last_stamps):
            self.images[kind] = deque(
                (msg for msg in self.images[kind] if _stamp_ns(msg) > stamp),
                maxlen=12,
            )
        return color, depth, self.infos["color"], self.infos["depth"]

    def diagnostics(self):
        return {
            "received": dict(self.received),
            "queued": {kind: len(queue) for kind, queue in self.images.items()},
            "camera_info_received": sorted(self.infos),
            "last_pair_stamps_ns": list(self.last_stamps),
        }


def _launch_driver(args, *, log=None):
    namespace = args.camera_name.strip("/")
    command = [
        "ros2", "launch", "orbbec_camera",
        getattr(args, "launch_file", "gemini_330_series.launch.py"),
        f"camera_name:={namespace}",
        f"serial_number:={args.serial}",
        f"color_width:={args.width}",
        f"color_height:={args.height}",
        f"color_fps:={args.fps}",
        f"depth_width:={args.width}",
        f"depth_height:={args.height}",
        f"depth_fps:={args.fps}",
        "color_qos:=default",
        "color_qos_depth:=5",
        "depth_qos:=default",
        "depth_qos_depth:=5",
        "depth_registration:=true",
        "align_mode:=SW",
        "enable_frame_sync:=true",
        "frame_aggregate_mode:=full_frame",
        "enable_depth_scale:=true",
        "enable_point_cloud:=false",
        "publish_tf:=false",
        "trigger_out_enabled:=false",
    ]
    print("[camera] launching:", " ".join(command), flush=True)
    return subprocess.Popen(command, start_new_session=True, stdout=log,
                            stderr=subprocess.STDOUT if log is not None else None)


def _stop_process(process):
    if process is None:
        return
    for signum, timeout in ((signal.SIGINT, 5), (signal.SIGTERM, 3), (signal.SIGKILL, 3)):
        try:
            os.killpg(process.pid, signum)
        except ProcessLookupError:
            break
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            continue
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            break
    if process.poll() is None:
        process.wait()


def _save_frame(args, rgb, depth_m, frame_index, stamp_ms, metadata):
    import cv2
    import numpy as np

    args.save_dir.mkdir(parents=True, exist_ok=True)
    rgb_path = args.save_dir / f"rgb_{frame_index:06d}.png"
    depth_path = args.save_dir / f"depth_m_{frame_index:06d}.npy"
    rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(rgb_path), rgb_bgr):
        raise RuntimeError(f"Could not write RGB image: {rgb_path}")
    np.save(depth_path, depth_m)
    metadata_path = args.save_dir / "camera_info.json"
    if not metadata_path.exists():
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(
        f"[camera] saved RGB={rgb_path} depth={depth_path} "
        f"timestamp={stamp_ms:.3f} ms",
        flush=True,
    )


def _crop_pair(rgb, depth_m, crop):
    if crop is None:
        return rgb, depth_m
    x, y, width, height = (int(value) for value in crop)
    if x < 0 or y < 0 or width <= 0 or height <= 0:
        raise RuntimeError(f"invalid crop {crop!r}")
    source_height, source_width = rgb.shape[:2]
    if x + width > source_width or y + height > source_height:
        raise RuntimeError(
            f"crop {crop!r} exceeds source frame {source_width}x{source_height}"
        )
    return rgb[y:y + height, x:x + width], depth_m[y:y + height, x:x + width]


def run(args):
    try:
        import cv2
        import numpy as np
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import CameraInfo, Image
        from orbbec_camera_msgs.srv import GetDeviceInfo
    except ImportError as exc:
        raise RuntimeError(
            "ROS 2 Python packages, sensor_msgs, orbbec_camera_msgs, OpenCV, "
            "or NumPy could not be imported. Source the ROS 2 and Orbbec "
            "environments and use a Python interpreter compatible with ROS."
        ) from exc

    driver_process = None
    context = Context()
    rclpy.init(context=context)
    node = None
    executor = None
    try:
        if not args.no_launch_driver:
            driver_process = _launch_driver(args)

        node = rclpy.create_node("linkerbot_camera_view", context=context)
        executor = SingleThreadedExecutor(context=context)
        executor.add_node(node)

        namespace = "/" + args.camera_name.strip("/")
        service_name = namespace + "/get_device_info"
        client = node.create_client(GetDeviceInfo, service_name)
        print(f"[camera] waiting for {service_name}", flush=True)
        deadline = time.monotonic() + 45.0
        while not client.wait_for_service(timeout_sec=0.5):
            if driver_process is not None and driver_process.poll() is not None:
                raise RuntimeError(
                    f"Orbbec launch exited with code {driver_process.returncode}"
                )
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Timed out waiting for {service_name}. Check the Orbbec driver, "
                    "camera serial, ROS_DOMAIN_ID, and sourced ROS environment."
                )

        future = client.call_async(GetDeviceInfo.Request())
        executor.spin_until_future_complete(future, timeout_sec=5.0)
        response = future.result() if future.done() else None
        if response is None or not response.success:
            raise RuntimeError(f"Could not verify the Orbbec device through {service_name}")
        device = response.info
        if device.serial_number != args.serial:
            raise RuntimeError(
                f"Connected camera serial {device.serial_number!r} does not match "
                f"requested serial {args.serial!r}"
            )

        print(
            f"[camera] connected: {device.name} | serial={device.serial_number} "
            f"| firmware={device.firmware_version}",
            flush=True,
        )

        buffer = RGBDPairBuffer()
        image_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
        info_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)

        for kind in ("color", "depth"):
            topic = f"{namespace}/{kind}"
            node.create_subscription(
                Image, topic + "/image_raw",
                lambda msg, key=kind: buffer.push_image(key, msg),
                image_qos,
            )
            node.create_subscription(
                CameraInfo, topic + "/camera_info",
                lambda msg, key=kind: buffer.push_info(key, msg),
                info_qos,
            )
            print(f"[camera] subscribed: {topic}/image_raw and {topic}/camera_info")

        print(
            "[camera] waiting for synchronized RGB-D frames "
            "(color/depth timestamp difference <= 15 ms)...",
            flush=True,
        )
        frame_count = 0
        last_pair = None
        last_metadata = None
        last_report = time.monotonic()
        last_pair_received_at = time.monotonic()

        while rclpy.ok(context=context):
            executor.spin_once(timeout_sec=0.05)
            pair = buffer.pop()
            if pair is None:
                if driver_process is not None and driver_process.poll() is not None:
                    raise RuntimeError(
                        f"Orbbec launch exited with code {driver_process.returncode}"
                    )
                now = time.monotonic()
                if now - last_pair_received_at > args.pair_timeout:
                    raise RuntimeError(
                        f"No synchronized RGB-D pair for {args.pair_timeout:g} s: "
                        f"{buffer.diagnostics()}"
                    )
                if now - last_report > 5:
                    print(f"[camera] waiting... {buffer.diagnostics()}", flush=True)
                    last_report = now
                continue

            last_pair_received_at = time.monotonic()
            color_msg, depth_msg, color_info, depth_info = pair
            color_size = (color_msg.width, color_msg.height)
            if (
                color_size != (depth_msg.width, depth_msg.height)
                or color_size != (color_info.width, color_info.height)
                or color_size != (depth_info.width, depth_info.height)
                or color_msg.header.frame_id != depth_msg.header.frame_id
                or color_msg.header.frame_id != color_info.header.frame_id
                or color_msg.header.frame_id != depth_info.header.frame_id
            ):
                raise RuntimeError(
                    "RGB, aligned depth, and CameraInfo are not in the same image size/frame. "
                    f"color={color_size}/{color_msg.header.frame_id}, "
                    f"depth={(depth_msg.width, depth_msg.height)}/{depth_msg.header.frame_id}, "
                    f"color_info={(color_info.width, color_info.height)}/{color_info.header.frame_id}, "
                    f"depth_info={(depth_info.width, depth_info.height)}/{depth_info.header.frame_id}"
                )

            K = np.asarray(color_info.k, dtype=np.float64).reshape(3, 3)
            D = np.asarray(color_info.d, dtype=np.float64)
            if not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
                raise RuntimeError("Invalid RGB camera intrinsic matrix in CameraInfo")
            if not np.allclose(K.ravel(), np.asarray(depth_info.k, dtype=np.float64)):
                raise RuntimeError("RGB and registered-depth CameraInfo intrinsics do not match")

            raw_rgb = _decode_rgb(color_msg)
            raw_depth_m = _decode_depth_m(depth_msg)
            rgb, depth_m = _crop_pair(raw_rgb, raw_depth_m, args.crop)
            if args.crop is not None:
                # Cropping shifts the principal point; keep K consistent with
                # the saved frames so offline PnP uses matching intrinsics.
                K = K.copy()
                K[0, 2] -= float(args.crop[0])
                K[1, 2] -= float(args.crop[1])
            frame_count += 1
            stamp_ms = _stamp_ns(color_msg) / 1_000_000.0
            metadata = {
                "camera_name": device.name,
                "serial": device.serial_number,
                "firmware": device.firmware_version,
                "camera_namespace": namespace,
                "color_topic": namespace + "/color/image_raw",
                "depth_topic": namespace + "/depth/image_raw",
                "color_info_topic": namespace + "/color/camera_info",
                "depth_info_topic": namespace + "/depth/camera_info",
                "rgb_resolution": [int(rgb.shape[1]), int(rgb.shape[0])],
                "source_rgb_resolution": list(color_size),
                "source_depth_resolution": [depth_msg.width, depth_msg.height],
                "crop_xywh": list(args.crop) if args.crop is not None else None,
                "rgb_encoding": color_msg.encoding,
                "depth_encoding": depth_msg.encoding,
                "depth_scale_m_per_unit": DEPTH_SCALE_M,
                "K": K.tolist(),
                "distortion_model": color_info.distortion_model,
                "dist_coeffs": D.tolist(),
                "frame_id": color_msg.header.frame_id,
                "timestamp_ms": stamp_ms,
                "rgb_depth_delta_ms": abs(
                    _stamp_ns(color_msg) - _stamp_ns(depth_msg)
                ) / 1_000_000.0,
            }
            last_pair = (rgb, depth_m, frame_count, stamp_ms)
            last_metadata = metadata

            valid_depth = int(np.count_nonzero(np.isfinite(depth_m) & (depth_m > 0)))
            if frame_count == 1 or frame_count % 30 == 0:
                print(
                    f"[camera] frame={frame_count} RGB={rgb.shape} "
                    f"depth={depth_m.shape} valid_depth={valid_depth} "
                    f"stamp={stamp_ms:.3f} ms "
                    f"pair_delta={metadata['rgb_depth_delta_ms']:.2f} ms",
                    flush=True,
                )

            if args.save_every_frame:
                _save_frame(args, rgb, depth_m, frame_count, stamp_ms, metadata)

            if not args.headless:
                rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                depth_vis = np.clip(depth_m / 2.0 * 255.0, 0, 255).astype(np.uint8)
                depth_vis[~np.isfinite(depth_m) | (depth_m <= 0)] = 0
                depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_TURBO)
                preview = np.hstack((rgb_bgr, depth_vis))
                cv2.imshow("Orbbec RGB | registered depth (0-2 m)", preview)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    print("[camera] quit requested", flush=True)
                    break
                if key in (ord("s"), ord("S")) and last_pair is not None:
                    _save_frame(
                        args, last_pair[0], last_pair[1], last_pair[2],
                        last_pair[3], last_metadata,
                    )

            if args.max_frames and frame_count >= args.max_frames:
                print(f"[camera] reached --max-frames={args.max_frames}", flush=True)
                break

        print(f"[camera] received {frame_count} synchronized RGB-D pairs.", flush=True)
        return 0
    finally:
        if not args.headless:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        if executor is not None:
            try:
                executor.shutdown()
            except Exception:
                pass
        if node is not None:
            try:
                node.destroy_node()
            except Exception:
                pass
        try:
            context.try_shutdown()
        except Exception:
            pass
        _stop_process(driver_process)


def main(argv=None):
    args = parse_args(argv)
    try:
        return run(args)
    except KeyboardInterrupt:
        print("\n[camera] interrupted", file=sys.stderr, flush=True)
        return 130
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"[camera] error: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    with runlog.session('camera_view'):
        raise SystemExit(main())
