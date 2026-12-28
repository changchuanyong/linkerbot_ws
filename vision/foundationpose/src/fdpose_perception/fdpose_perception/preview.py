"""Full-resolution desktop view of FoundationPose inference frames."""

import json
import math
import multiprocessing as mp
from queue import Empty, Full
from dataclasses import dataclass
import threading
import time

import cv2
import numpy as np

# Shared stats layout: [count, duration] followed by four sample rings.
_RING = 512
_LAG = 2
_INTERVAL = _LAG + _RING
_SUBMIT_AGE = _INTERVAL + _RING
_POSE_AGE = _SUBMIT_AGE + _RING
_STATS_LEN = _POSE_AGE + _RING


def _put_latest(queue, update):
    """Place update, evicting one stale item when full. Return (placed, dropped)."""
    try:
        queue.put_nowait(update)
        return True, False
    except Full:
        pass
    dropped = False
    try:
        queue.get_nowait()
        dropped = True
    except Empty:
        pass
    try:
        queue.put_nowait(update)
        return True, dropped
    except Full:
        return False, dropped


def _ring_stats(values):
    samples = [value for value in values if math.isfinite(value)]
    if not samples:
        return None
    return {
        "p50": float(np.percentile(samples, 50)),
        "p95": float(np.percentile(samples, 95)),
        "max": float(max(samples)),
    }


@dataclass(frozen=True)
class PreviewOverlay:
    """Thread-safe preview state payload.

    ``image`` is an optional already-composited RGB image.  Keeping the payload
    image-based lets the GUI process remain independent of FoundationPose and
    CUDA.  Callers that need a different overlay representation can place it in
    ``payload`` and provide a ``compose`` callback to :class:`CameraPreviewWorker`.
    ``layer`` is an optional sparse ``(mask, rgb)`` overlay composited onto the
    newest camera frame, used for 2D detection boxes and registration masks.
    """

    image: object = None
    status: str = ""
    target: object = None
    visible: bool = True
    payload: object = None
    layer: object = None


_UNSET = object()


class PreviewOverlayState:
    """Small lock-protected holder for the latest pose overlay and status."""

    def __init__(self):
        self._lock = threading.RLock()
        self._state = PreviewOverlay()

    def update(
        self,
        *,
        image=None,
        status=None,
        target=None,
        visible=None,
        payload=None,
        layer=_UNSET,
    ):
        """Replace only supplied fields and publish one coherent snapshot."""
        with self._lock:
            old = self._state
            self._state = PreviewOverlay(
                image=old.image if image is None else image,
                status=old.status if status is None else str(status),
                target=old.target if target is None else target,
                visible=old.visible if visible is None else bool(visible),
                payload=old.payload if payload is None else payload,
                layer=old.layer if layer is _UNSET else layer,
            )

    def pose_active(self):
        """Whether the last published pose payload should be drawn."""
        with self._lock:
            state = self._state
            return state.visible and isinstance(state.payload, dict)

    def clear(self, status=""):
        """Remove the pose overlay immediately while retaining a status string."""
        with self._lock:
            self._state = PreviewOverlay(status=str(status), visible=False)

    def snapshot(self):
        with self._lock:
            state = self._state
            image = state.image
            if hasattr(image, "copy"):
                image = image.copy()
            return PreviewOverlay(
                image=image,
                status=state.status,
                target=state.target,
                visible=state.visible,
                payload=state.payload,
                layer=state.layer,
            )


class _TkView:
    """One tkinter window showing a single image; callers choose caption or title."""

    def __init__(self, title, *, waiting=None):
        import tkinter as tk
        from PIL import Image, ImageTk

        self.root = tk.Tk()
        self.root.title(title)
        self.label = (
            tk.Label(self.root, text=waiting, compound="top")
            if waiting is not None
            else tk.Label(self.root)
        )
        self.label.pack()
        self._Image = Image
        self._PhotoImage = ImageTk.PhotoImage
        self.photo = None

    def bind_stop(self, callback):
        self.root.protocol("WM_DELETE_WINDOW", callback)
        for key in ("<Escape>", "<q>", "<Q>"):
            self.root.bind(key, lambda _: callback())

    def show(self, rgb, *, caption=None, title=None):
        if title is not None:
            self.root.title(title)
        image = self._Image.fromarray(rgb)
        if self.photo is None:
            self.photo = self._PhotoImage(image)
            self.label.configure(image=self.photo)
        else:
            self.photo.paste(image)
        if caption is not None:
            self.label.configure(text=caption)

    def destroy(self):
        self.root.destroy()


def _read_selection(selection):
    if selection is not None:
        with selection.get_lock():
            return tuple(selection[:])
    return None


def _set_selection(selection, class_id):
    with selection.get_lock():
        if selection[1] == class_id:
            return False
        selection[:] = (selection[0] + 1, class_id)
        return True


def _caption(status, source):
    """Build the common caption without requiring a pose-processing thread."""
    if source is None:
        return status or ""
    try:
        number, timestamp = source
        return f"{status}\nSource frame {number} | ROS {timestamp / 1000:.3f} s"
    except (TypeError, ValueError):
        return status or ""


def _overlay_image(rgb, overlay):
    """Return an RGB frame for the GUI from an optional overlay snapshot."""
    if overlay is None:
        return rgb
    if isinstance(overlay, PreviewOverlay):
        if overlay.layer is not None:
            mask, layer = overlay.layer
            if (
                mask is not None
                and layer is not None
                and mask.shape == rgb.shape[:2]
                and layer.shape == rgb.shape
            ):
                output = np.array(rgb, copy=True)
                np.copyto(output, layer, where=mask[..., None])
                return output
        if not overlay.visible or overlay.image is None:
            return rgb
        overlay = overlay.image
    elif isinstance(overlay, dict):
        if not overlay.get("visible", True):
            return rgb
        overlay = overlay.get("image")
    if overlay is None:
        return rgb
    image = getattr(overlay, "shape", None)
    if image != getattr(rgb, "shape", None):
        return rgb
    return overlay


def _display(
    title,
    updates,
    stopped,
    stats,
    selection,
    names,
    shared_frame=None,
    frame_lock=None,
    frame_shape=None,
    display_max_width=640,
):
    view = _TkView(f"FoundationPose | {title}", waiting="Waiting for pose")
    view.bind_stop(stopped.set)
    if selection is not None:
        from tkinter import ttk

        row = ttk.Frame(view.root, padding=(8, 6))
        row.pack(side="top", fill="x", before=view.label)
        ttk.Label(row, text="管件类别 / Pipe type").pack(side="left", padx=(0, 8))
        selector = ttk.Combobox(row, state="readonly", values=names, width=23)
        selector.current(_read_selection(selection)[1])
        selector.pack(side="left")
        ttk.Label(row, text="黄色：YOLO 2D 框    彩色轴：FoundationPose").pack(side="left", padx=12)

        def on_select(_event):
            if selector.current() >= 0 and _set_selection(selection, selector.current()):
                view.label.configure(image="", text=f"{selector.get()} | 切换模型并重新注册…")
                view.photo = None

        selector.bind("<<ComboboxSelected>>", on_select)
    first = None
    last_show = None
    try:
        while not stopped.is_set():
            view.root.update()
            try:
                target, status, rgb, stamp_ms = updates.get(timeout=0.005)
            except Empty:
                continue
            if target != _read_selection(selection):
                continue  # A queued frame belongs to the previous target.
            if rgb is None and shared_frame is not None and frame_shape is not None:
                with frame_lock:
                    rgb = np.frombuffer(shared_frame, dtype=np.uint8).reshape(frame_shape).copy()
            if rgb is None:
                continue
            if display_max_width and rgb.shape[1] > display_max_width:
                scale = display_max_width / rgb.shape[1]
                rgb = cv2.resize(
                    rgb,
                    (display_max_width, max(1, round(rgb.shape[0] * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            view.show(rgb, caption=status)
            now = time.monotonic()
            wall_ms = time.time() * 1000.0
            if first is None:
                first = now
            with stats.get_lock():
                cursor = int(stats[0]) % _RING
                stats[0] += 1
                stats[1] = now - first
                if stamp_ms is not None:
                    stats[_LAG + cursor] = wall_ms - stamp_ms
                if last_show is not None:
                    stats[_INTERVAL + cursor] = (now - last_show) * 1000.0
            last_show = now
    except KeyboardInterrupt:
        stopped.set()
    finally:
        view.destroy()


class GeminiPreview:
    def __init__(
        self, title, *, names=(), initial_class=0, frame_shape=None, display_max_width=640
    ):
        ctx = mp.get_context("spawn")  # Do not fork the initialized CUDA runtime.
        self.updates = ctx.Queue(maxsize=1)
        self.stop = ctx.Event()
        self.stats = ctx.Array("d", _STATS_LEN)
        with self.stats.get_lock():
            self.stats[:] = [float("nan")] * _STATS_LEN
            self.stats[0] = 0.0
            self.stats[1] = 0.0
        self.submitted = ctx.Value("q", 0)
        self.queue_drops = ctx.Value("q", 0)
        self.selection = ctx.Array("q", [0, initial_class]) if names else None
        self.display_max_width = display_max_width
        if frame_shape is not None:
            frame_shape = tuple(int(value) for value in frame_shape)
            if len(frame_shape) != 3 or frame_shape[2] != 3 or min(frame_shape) <= 0:
                raise ValueError(f"frame_shape must be HxWx3, got {frame_shape!r}")
            self.frame_shape = frame_shape
            self.frame_lock = ctx.Lock()
            self.shared_frame = ctx.RawArray("B", int(np.prod(frame_shape)))
        else:
            self.frame_shape = None
            self.frame_lock = None
            self.shared_frame = None
        self.process = ctx.Process(
            target=_display,
            daemon=True,
            args=(
                title,
                self.updates,
                self.stop,
                self.stats,
                self.selection,
                names,
                self.shared_frame,
                self.frame_lock,
                self.frame_shape,
                self.display_max_width,
            ),
        )
        self.process.start()
        self.source = None

    @property
    def closed(self):
        if self.process.exitcode not in (None, 0):
            raise RuntimeError(f"Gemini preview exited with status {self.process.exitcode}")
        return self.stop.is_set()

    def selected(self):
        return _read_selection(self.selection)

    def present(self, bgr, status, *, target=None):
        if self.closed or target != self.selected():
            return False
        number, timestamp = self.source
        caption = _caption(status, self.source)
        try:
            self.updates.put_nowait((target, caption, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), timestamp))
        except Full:
            pass  # Never block inference on a busy display.
        return True

    def present_camera(
        self, rgb, status="", *, source=None, target=None, overlay=None, pose_stamp_ms=None
    ):
        """Submit the newest RGB frame without waiting for FoundationPose.

        ``rgb`` is RGB8.  ``overlay`` may be a :class:`PreviewOverlay`, a
        compatible mapping, or an RGB image with the same shape as ``rgb``.
        Submission is latest-only and never blocks the inference or capture
        thread.
        """
        if self.closed or (target is not None and target != self.selected()):
            return False
        image = _overlay_image(rgb, overlay)
        caption = _caption(status, source)
        stamp_ms = source[1] if source is not None else None
        wall_ms = time.time() * 1000.0
        with self.submitted.get_lock():
            self.submitted.value += 1
            cursor = int(self.submitted.value) % _RING
        pose_stamp = pose_stamp_ms
        if pose_stamp is None:
            payload = getattr(overlay, "payload", None)
            if payload is None and isinstance(overlay, dict):
                payload = overlay.get("payload")
            pose_stamp = payload.get("frame_stamp_ms") if isinstance(payload, dict) else None
        with self.stats.get_lock():
            if stamp_ms is not None:
                self.stats[_SUBMIT_AGE + cursor] = wall_ms - stamp_ms
            if pose_stamp is not None:
                self.stats[_POSE_AGE + cursor] = wall_ms - pose_stamp
        if self.shared_frame is not None and tuple(image.shape) == self.frame_shape:
            with self.frame_lock:
                np.copyto(
                    np.frombuffer(self.shared_frame, dtype=np.uint8).reshape(self.frame_shape),
                    np.ascontiguousarray(image),
                )
            update = (target, caption, None, stamp_ms)
        else:
            update = (target, caption, image, stamp_ms)
        # Camera preview is latest-only: a slow Tk paint must not make the
        # display lag behind the camera indefinitely.
        _, dropped = _put_latest(self.updates, update)
        if dropped:
            with self.queue_drops.get_lock():
                self.queue_drops.value += 1
        return True

    def measurements(self):
        with self.stats.get_lock():
            snapshot = self.stats[:]
        count, seconds = snapshot[0], snapshot[1]
        with self.submitted.get_lock():
            submitted = self.submitted.value
        with self.queue_drops.get_lock():
            queue_drops = self.queue_drops.value
        return {
            "preview_frames": int(count),
            "preview_duration_s": seconds,
            "preview_fps": (count - 1) / seconds if seconds > 0 else None,
            "preview_submitted": int(submitted),
            "preview_queue_drops": int(queue_drops),
            "preview_display_lag_ms": _ring_stats(snapshot[_LAG:_LAG + _RING]),
            "preview_display_interval_ms": _ring_stats(snapshot[_INTERVAL:_INTERVAL + _RING]),
            "preview_submit_age_ms": _ring_stats(snapshot[_SUBMIT_AGE:_SUBMIT_AGE + _RING]),
            "preview_pose_age_ms": _ring_stats(snapshot[_POSE_AGE:_POSE_AGE + _RING]),
        }

    def close(self):
        self.stop.set()
        self.process.join(timeout=3)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join()
        self.updates.cancel_join_thread()
        self.updates.close()


class CameraPreviewWorker:
    """Push latest camera RGB frames to a :class:`GeminiPreview` instance.

    The camera object must expose ``read_latest_color(last_revision, timeout)``
    or the equivalent ``latest_color`` callable
    and return ``(rgb, revision, timestamp_ms)``.  This worker never calls the
    RGB-D ``read_frame`` method, so it cannot consume frames needed by tracking.
    """

    def __init__(
        self,
        camera,
        preview,
        overlay_state=None,
        *,
        target_provider=None,
        status_provider=None,
        compose=None,
        fps=30.0,
    ):
        self.camera = camera
        self.preview = preview
        self.overlay_state = overlay_state
        self.target_provider = target_provider
        self.status_provider = status_provider
        self.compose = compose
        self.period = 1.0 / max(float(fps), 1.0)
        self.stop = threading.Event()
        self.error = None
        self._thread = None
        self._revision = 0

    @property
    def alive(self):
        return bool(self._thread and self._thread.is_alive())

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="fdpose-preview", daemon=True)
            self._thread.start()
        return self

    def _read_latest(self, timeout):
        reader = getattr(self.camera, "read_latest_color", None)
        if reader is None:
            reader = getattr(self.camera, "latest_color", None)
        if reader is None:
            raise RuntimeError(
                "Camera preview requires read_latest_color/latest_color(last_revision, timeout)"
            )
        try:
            return reader(self._revision, timeout=timeout)
        except TypeError:
            return reader(self._revision)

    def _run(self):
        next_tick = time.monotonic()
        try:
            while not self.stop.is_set():
                if getattr(self.preview, "closed", False):
                    break
                now = time.monotonic()
                wait = max(0.0, next_tick - now)
                frame = self._read_latest(wait)
                if frame is None:
                    next_tick = max(next_tick, time.monotonic() + self.period)
                    continue
                rgb, revision, timestamp = frame
                if revision <= self._revision:
                    next_tick = max(next_tick, time.monotonic() + self.period)
                    continue
                self._revision = revision
                overlay = (
                    self.overlay_state.snapshot() if self.overlay_state is not None else None
                )
                target = (
                    self.target_provider()
                    if self.target_provider is not None
                    else getattr(overlay, "target", None) if overlay is not None else None
                )
                if (
                    overlay is not None
                    and overlay.target is not None
                    and overlay.target != target
                ):
                    overlay = None
                status = (
                    self.status_provider(overlay)
                    if self.status_provider is not None
                    else getattr(overlay, "status", "") if overlay is not None else ""
                )
                payload = getattr(overlay, "payload", None)
                pose_stamp_ms = (
                    payload.get("frame_stamp_ms") if isinstance(payload, dict) else None
                )
                if self.compose is not None:
                    rgb = self.compose(rgb, overlay)
                    overlay = None
                if not self.preview.present_camera(
                    rgb,
                    status,
                    source=(revision, timestamp),
                    target=target,
                    overlay=overlay,
                    pose_stamp_ms=pose_stamp_ms,
                ):
                    break
                next_tick = max(next_tick + self.period, time.monotonic())
        except BaseException as exc:
            # Like the former receiver-thread sink: detach preview updates but
            # keep the GUI and the tracking session alive.
            self.error = exc
            print(json.dumps({"event": "preview_worker_error", "reason": str(exc)}), flush=True)
        finally:
            self.stop.set()

    def close(self, timeout=2.0):
        self.stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)


class PreviewWindow:
    """Show FoundationPose overlays on the Jetson desktop."""

    def __init__(self, camera_name):
        self.title = f"FoundationPose | {camera_name}"
        self.view = _TkView(self.title)
        self.view.bind_stop(self.request_close)
        self.closed = False

    def request_close(self, _event=None):
        self.closed = True

    def present(self, bgr, status):
        self.view.show(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), title=f"{self.title} | {status}")
        self.view.root.update()
        return not self.closed

    def close(self):
        self.view.destroy()


def make_preview(camera_name, *, show, spawned, names=(), initial_class=0, frame_shape=None):
    """Return (live_preview, preview); only the spawned view reports measurements."""
    if not show:
        return None, None
    if spawned:
        view = GeminiPreview(
            camera_name,
            names=names,
            initial_class=initial_class,
            frame_shape=frame_shape,
        )
        return view, view
    return None, PreviewWindow(camera_name)
