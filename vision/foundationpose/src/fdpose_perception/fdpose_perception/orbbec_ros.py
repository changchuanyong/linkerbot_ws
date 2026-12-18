"""Subscribe to one Gemini 335L/336L running the Orbbec ROS 2 driver."""

from contextlib import ExitStack, contextmanager
from collections import deque
import threading
import time

import cv2
import numpy as np

from fdpose_perception.camera import RGBDStream, RGBDTimeout, rectify_maps


# The Orbbec ROS driver multiplies raw depth by the device ValueScale before
# publishing 16UC1: the topic already carries millimeters, not SDK raw counts.
DEPTH_SCALE_M = 0.001
MAX_PAIR_DELTA_NS = 15_000_000


def stamp_ns(message):
    stamp = message.header.stamp
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def image_array(message, dtype, channels):
    dtype = np.dtype(dtype)
    row_bytes = message.width * channels * dtype.itemsize
    if message.step < row_bytes or len(message.data) != message.step * message.height:
        raise RuntimeError("Invalid Orbbec ROS image stride or payload size")
    rows = np.frombuffer(message.data, dtype=np.uint8).reshape(message.height, message.step)
    shape = (
        (message.height, message.width, channels)
        if channels > 1
        else (message.height, message.width)
    )
    return np.ascontiguousarray(rows[:, :row_bytes]).view(dtype).reshape(shape)


def aligned_calibration(color, depth, color_info, depth_info):
    size = (color.width, color.height)
    frame = color.header.frame_id
    if (
        not all(value > 0 for value in size)
        or not frame.endswith("_color_optical_frame")
        or any(
            (msg.width, msg.height) != size or msg.header.frame_id != frame
            for msg in (depth, color_info, depth_info)
        )
    ):
        raise RuntimeError("Expected depth and CameraInfo registered to the color optical frame")
    K = np.asarray(color_info.k, dtype=float).reshape(3, 3)
    if (
        not np.isfinite(K).all()
        or min(K[0, 0], K[1, 1]) <= 0
        or not np.allclose(K.ravel(), depth_info.k)
    ):
        raise RuntimeError("Invalid or mismatched color and aligned depth intrinsics")
    distortion = np.asarray(color_info.d, dtype=float)
    if not np.isfinite(distortion).all() or (
        np.any(distortion)
        and (
            color_info.distortion_model not in ("plumb_bob", "rational_polynomial")
            or len(distortion) not in (4, 5, 8)
        )
    ):
        raise RuntimeError(f"Unsupported Orbbec color distortion: {color_info.distortion_model}")
    return K, distortion


def decode_pair(color, depth, rectify=None):
    if color.encoding not in ("rgb8", "bgr8") or depth.encoding != "16UC1":
        raise RuntimeError(
            f"Expected RGB8/BGR8 and millimeter 16UC1, got {color.encoding}/{depth.encoding}"
        )
    rgb = image_array(color, np.uint8, 3)
    if color.encoding == "bgr8":
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    z = image_array(depth, ">u2" if depth.is_bigendian else "<u2", 1).astype(np.float32)
    z *= DEPTH_SCALE_M
    if rectify is not None:
        rgb = cv2.remap(rgb, *rectify, cv2.INTER_LINEAR)
        z = cv2.remap(z, *rectify, cv2.INTER_NEAREST)
    return rgb, z


class PairBuffer:
    """Bounded timestamp queues tolerate interleaved ROS callback delivery.

    Keep the newest valid pair; never reuse a timestamp or relax the 15 ms gate.
    All methods are called with the source condition lock held.
    """

    def __init__(self):
        self.images = {kind: deque(maxlen=12) for kind in ("color", "depth")}
        self.infos = {}
        self.last_stamps = (0, 0)
        self.received = {"color": 0, "depth": 0}

    def push_image(self, kind, message):
        self.images[kind].append(message)
        self.received[kind] += 1

    def pop(self):
        if len(self.infos) != 2:
            return None
        candidates = []
        for color in self.images["color"]:
            cs = stamp_ns(color)
            if cs <= self.last_stamps[0]:
                continue
            for depth in self.images["depth"]:
                ds = stamp_ns(depth)
                if ds > self.last_stamps[1] and abs(cs - ds) <= MAX_PAIR_DELTA_NS:
                    candidates.append((cs, ds, color, depth))
        if not candidates:
            return None
        cs, ds, color, depth = max(
            candidates, key=lambda row: (min(row[:2]), -abs(row[0] - row[1]))
        )
        self.last_stamps = cs, ds
        for kind, stamp in zip(("color", "depth"), self.last_stamps):
            self.images[kind] = deque(
                (msg for msg in self.images[kind] if stamp_ns(msg) > stamp), maxlen=12
            )
        return color, depth, self.infos["color"], self.infos["depth"]

    def diagnostics(self):
        return {
            "received": dict(self.received),
            "queued": {kind: len(queue) for kind, queue in self.images.items()},
            "last_pair_stamps": list(self.last_stamps),
            "latest_stamps": {
                kind: stamp_ns(queue[-1]) if queue else None for kind, queue in self.images.items()
            },
        }


class OrbbecRosSource:
    """Gemini RGB-D over ROS: verify the device, then pair color/depth in the color optical frame."""

    def __init__(self, node, executor, serial, namespace="/gemini"):
        from orbbec_camera_msgs.srv import GetDeviceInfo
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import CameraInfo, Image

        namespace = "/" + namespace.strip("/")
        if namespace == "/":
            raise ValueError("An explicit camera namespace is required")
        client = node.create_client(GetDeviceInfo, namespace + "/get_device_info")
        if not client.wait_for_service(timeout_sec=8.0):
            raise RuntimeError(
                f"No Orbbec device info service under {namespace}; check the ROS domain and namespace"
            )
        future = client.call_async(GetDeviceInfo.Request())
        executor.spin_until_future_complete(future, timeout_sec=4.0)
        response = future.result() if future.done() else None
        if response is None or not response.success:
            raise RuntimeError(f"Orbbec device info request failed under {namespace}")
        device = response.info
        if (
            device.serial_number != serial
            or "gemini" not in device.name.lower()
            or device.name.strip().upper().split()[-1] not in ("335L", "336L")
        ):
            raise RuntimeError(
                f"Unexpected Orbbec camera {device.name} {device.serial_number}, expected {serial}"
            )

        self._executor = executor
        self._buffer = PairBuffer()
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._spin_error = None
        # A missing image leaves its matching color or depth frame unusable.
        image_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
        info_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        for kind in ("color", "depth"):
            path = f"{namespace}/{kind}"
            node.create_subscription(
                Image,
                path + "/image_raw",
                lambda msg, key=kind: self._receive_image(key, msg),
                image_qos,
            )
            node.create_subscription(
                CameraInfo,
                path + "/camera_info",
                lambda msg, key=kind: self._receive_info(key, msg),
                info_qos,
            )

        self._thread = threading.Thread(target=self._spin, name="orbbec-rgbd", daemon=True)
        self._thread.start()
        try:
            first = self._next_pair(timeout=15.0)
        except BaseException:
            self.close()
            raise
        K, distortion = aligned_calibration(*first)
        w, h = first[0].width, first[0].height
        frame_id = first[0].header.frame_id
        self._rectify = rectify_maps(K, distortion, (w, h))
        self._w, self._h, self._frame_id = w, h, frame_id
        self._K, self._distortion = K, distortion
        self._first = first
        self._frame_number = 0
        self.K = K
        self.metadata = {
            "camera": device.name,
            "serial": device.serial_number,
            "firmware": device.firmware_version,
            "rgb_resolution": [w, h],
            "depth_resolution": [w, h],
            "K": K.tolist(),
            "dist_coeffs": distortion.tolist(),
            "depth_scale_m": DEPTH_SCALE_M,
            "timestamp_source": "ros_color_header",
            "frame_id": frame_id,
            "camera_namespace": namespace,
        }
        self.ros_stamp_ns = lambda: self._buffer.last_stamps[0]

    def _receive_image(self, kind, message):
        with self._condition:
            self._buffer.push_image(kind, message)
            self._condition.notify_all()

    def _receive_info(self, kind, message):
        with self._condition:
            self._buffer.infos[kind] = message
            self._condition.notify_all()

    def _spin(self):
        try:
            while not self._stop.is_set():
                self._executor.spin_once(timeout_sec=0.1)
        except Exception as exc:
            with self._condition:
                self._spin_error = exc
                self._condition.notify_all()

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2.0)

    def _next_pair(self, timeout=4.0):
        deadline = time.monotonic() + timeout
        with self._condition:
            while time.monotonic() < deadline:
                if self._spin_error is not None:
                    raise RuntimeError("Orbbec ROS receiver failed") from self._spin_error
                pair = self._buffer.pop()
                if pair is not None:
                    return pair
                self._condition.wait(timeout=min(0.1, max(0, deadline - time.monotonic())))
            diagnostics = self._buffer.diagnostics()
        raise RGBDTimeout(f"No synchronized RGB-D pair within {timeout:g} s: {diagnostics}")

    def read_frame(self):
        pair = self._first if self._first is not None else self._next_pair()
        self._first = None
        color, depth, _, _ = pair
        observed_K, observed_d = aligned_calibration(*pair)
        if (
            (color.width, color.height, color.header.frame_id) != (self._w, self._h, self._frame_id)
            or not np.array_equal(observed_K, self._K)
            or not np.array_equal(observed_d, self._distortion)
        ):
            raise RuntimeError(
                "Orbbec camera calibration or stream format changed; restart tracking"
            )
        rgb, meters = decode_pair(color, depth, self._rectify)
        self._frame_number += 1
        return rgb, meters, self._frame_number, stamp_ns(color) / 1_000_000


@contextmanager
def open_orbbec_ros(serial, namespace="/gemini"):
    try:
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
    except ImportError as exc:
        raise RuntimeError(
            "Source ROS 2 and the Orbbec driver workspace before running the RGB-D client"
        ) from exc

    context = Context()
    rclpy.init(context=context)
    with ExitStack() as stack:
        stack.callback(context.try_shutdown)
        node = rclpy.create_node("fdpose_rgbd", context=context, enable_rosout=False)
        stack.callback(node.destroy_node)
        executor = SingleThreadedExecutor(context=context)
        executor.add_node(node)
        stack.callback(executor.shutdown)
        source = OrbbecRosSource(node, executor, serial, namespace)
        stack.callback(source.close)
        yield RGBDStream(source.K, source.metadata, source.read_frame, source.ros_stamp_ns)
