"""Single Orbbec Gemini head camera for the Fast-RUA observation contract.

Upstream CalibratedCameras hardcodes two views, so this rig ships its own
holder: one persistent rclpy node subscribed to /gemini RGB-D (BEST_EFFORT),
frames paired by camera_view.RGBDPairBuffer. Live CameraInfo K is authoritative;
the config K is the calibration-time reference and must match. There is no
wrist camera on this rig; wrist requests are refused, never faked.
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np

from . import _workspace

ALIASES = {
    "head": "over_shoulder",
    "external": "over_shoulder",
    "front": "over_shoulder",
    "agentview": "over_shoulder",
    "over_shoulder": "over_shoulder",
}


def resize_rgbd(rgb, depth_m, K, out_size):
    """Resize RGB+depth together with the half-pixel K convention.

    cx' = (cx + 0.5) * sx - 0.5 (same for cy); depth NEAREST, invalid -> NaN.
    """
    import cv2

    out_w, out_h = (int(v) for v in out_size)
    in_h, in_w = rgb.shape[:2]
    sx, sy = out_w / in_w, out_h / in_h
    rgb_out = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)
    depth = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(depth) & (depth > 0)
    depth_clean = np.where(valid, depth, 0.0).astype(np.float32)
    depth_out = cv2.resize(depth_clean, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
    valid_out = cv2.resize(valid.astype(np.uint8), (out_w, out_h),
                           interpolation=cv2.INTER_NEAREST) > 0
    depth_out = np.where(valid_out, depth_out, np.nan).astype(np.float32)
    K_out = np.asarray(K, dtype=float).copy()
    K_out[0, 0] *= sx
    K_out[1, 1] *= sy
    K_out[0, 2] = (K_out[0, 2] + 0.5) * sx - 0.5
    K_out[1, 2] = (K_out[1, 2] + 0.5) * sy - 0.5
    return rgb_out, depth_out, K_out


class OrbbecCameras:
    external = "over_shoulder"

    def __init__(self, config, *, log=None):
        self.log = log or (lambda event: None)
        entries = config["cameras"]
        if len(entries) != 1 or entries[0]["name"] != "over_shoulder":
            raise ValueError("this rig exposes exactly one camera: over_shoulder")
        self.spec = entries[0]
        if self.spec.get("transform_name") != "T_base_camera":
            raise ValueError("camera transform_name must be T_base_camera (eye-to-hand)")
        self.K_ref = np.asarray(self.spec["K"], dtype=float).reshape(3, 3)
        self.T_base_camera = np.asarray(self.spec["transform"], dtype=float).reshape(4, 4)
        self.output_size = self.spec.get("output_size")
        self._cache = {}
        self._last_stamp = None
        self._session = None
        self._node = None
        self._executor = None
        self._context = None
        self._buffer = None

    # -- naming ------------------------------------------------------------
    def name(self, name) -> str:
        key = str(name).strip().lower()
        if key in ("wrist", "left_wrist", "right_wrist", "wrist_left", "wrist_right"):
            raise ValueError("no wrist camera on this rig; use over_shoulder (head)")
        if key not in ALIASES:
            raise ValueError(f"unknown camera {name!r}; this rig has over_shoulder only")
        return ALIASES[key]

    # -- lifecycle ---------------------------------------------------------
    def open(self, camera_args=None):
        root = _workspace.find_workspace_root()
        _workspace.ensure_tools(root)
        import grasp_camera

        spec = self.spec
        args = SimpleNamespace(
            camera_name=spec.get("camera_name", "gemini"),
            serial=spec.get("serial", "CP2C5630002S"),
            width=int(spec["image_size"][0]),
            height=int(spec["image_size"][1]),
            fps=30,
            no_launch_driver=bool(getattr(camera_args, "no_launch_driver", False)),
            camera_startup_timeout=float(getattr(camera_args, "camera_startup_timeout", 45.0)),
        )
        self._session = grasp_camera.session(args)
        self._session.__enter__()
        try:
            self._start_node(args.camera_name)
        except Exception:
            self._session.__exit__(None, None, None)
            self._session = None
            raise

    def _start_node(self, camera_name):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import CameraInfo, Image

        import camera_view

        self._context = rclpy.context.Context()
        rclpy.init(context=self._context)
        self._node = rclpy.create_node("fastrua_linkerbot_rgbd", context=self._context,
                                       enable_rosout=False)
        self._executor = SingleThreadedExecutor(context=self._context)
        self._executor.add_node(self._node)
        self._buffer = camera_view.RGBDPairBuffer()
        namespace = "/" + camera_name.strip("/")
        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        for kind in ("color", "depth"):
            topic = f"{namespace}/{kind}"
            self._node.create_subscription(
                Image, topic + "/image_raw",
                lambda msg, k=kind: self._buffer.push_image(k, msg), qos)
            self._node.create_subscription(
                CameraInfo, topic + "/camera_info",
                lambda msg, k=kind: self._buffer.push_info(k, msg), qos)

    def close(self):
        try:
            if self._executor is not None:
                self._executor.remove_node(self._node)
                self._executor.shutdown()
            if self._node is not None:
                self._node.destroy_node()
            if self._context is not None:
                self._context.try_shutdown()
        finally:
            self._node = self._executor = self._context = self._buffer = None
            if self._session is not None:
                self._session.__exit__(None, None, None)
                self._session = None
            self._cache = {}

    # -- frames ------------------------------------------------------------
    def refresh(self, names, *, step=0) -> dict:
        import camera_view
        from rua_harness.vision.cameras import Camera
        from rua_harness.vision.rgbd import DepthView

        wanted = [self.name(n) for n in names]
        # driver/subscriber discovery ramps up over a few seconds; a short
        # window sees unpaired stamps right after open (capture_rgbd uses 10s+)
        deadline = time.monotonic() + float(self.spec.get("refresh_timeout_s", 6.0))
        pair = None
        while time.monotonic() < deadline:
            self._executor.spin_once(timeout_sec=0.1)
            candidate = self._buffer.pop()
            if candidate is None:
                continue
            stamp = camera_view._stamp_ns(candidate[0])
            if self._last_stamp is not None and stamp <= self._last_stamp:
                continue
            pair = candidate
            break
        if pair is None:
            raise TimeoutError(
                f"no fresh RGB-D pair within {self.spec.get('refresh_timeout_s', 6.0)}s; "
                f"buffer={self._buffer.diagnostics()}"
            )
        color_msg, depth_msg, color_info, depth_info = pair
        sizes = {(m.width, m.height, m.header.frame_id)
                 for m in (color_msg, depth_msg, color_info, depth_info)}
        if len(sizes) != 1:
            raise RuntimeError(f"RGB/depth/CameraInfo not aligned: {sorted(sizes)}")
        K_live = np.asarray(color_info.k, dtype=float).reshape(3, 3)
        if not np.allclose(K_live, np.asarray(depth_info.k, dtype=float).reshape(3, 3)):
            raise RuntimeError("RGB and registered-depth intrinsics differ")
        if not np.allclose(K_live, self.K_ref, atol=0.05):
            raise RuntimeError(
                "live CameraInfo K differs from calibrated config K; resolution or "
                "alignment mode changed — regenerate the config and re-verify Stage A"
            )
        rgb = camera_view._decode_rgb(color_msg)
        depth = camera_view._decode_depth_m(depth_msg)
        K = K_live
        if self.output_size:
            rgb, depth, K = resize_rgbd(rgb, depth, K, self.output_size)
        height, width = rgb.shape[:2]
        camera = Camera.from_cv("over_shoulder", K, self.T_base_camera, width, height)
        view = DepthView(
            "over_shoulder", rgb, depth.astype(np.float32), camera,
            np.zeros((height, width), dtype=bool),
            step=step, frame_id=f"gemini:{camera_view._stamp_ns(color_msg)}",
        )
        self._last_stamp = camera_view._stamp_ns(color_msg)
        self._cache = {"over_shoulder": view}
        return {name: self._cache[name] for name in wanted}

    def cached(self, names) -> dict:
        if not self._cache:
            raise RuntimeError("no cached frames; call refresh first")
        return {self.name(n): self._cache[self.name(n)] for n in names}

    @property
    def cache(self) -> dict:
        return dict(self._cache)

    def invalidate(self) -> None:
        self._cache = {}