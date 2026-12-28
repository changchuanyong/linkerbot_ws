"""Latest-only preview worker tests without ROS, CUDA, or a GUI."""

import threading
import time
import unittest
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/fdpose_perception"))
from fdpose_perception.preview import CameraPreviewWorker, PreviewOverlayState


class FakeCamera:
    def __init__(self):
        self.revision = 0

    def read_latest_color(self, last_revision, timeout=0.1):
        deadline = time.monotonic() + timeout
        while self.revision <= last_revision and time.monotonic() < deadline:
            time.sleep(0.001)
        if self.revision <= last_revision:
            return None
        return np.zeros((4, 6, 3), dtype=np.uint8), self.revision, float(self.revision)


class FakePreview:
    def __init__(self):
        self.frames = []
        self.closed = False

    def present_camera(self, rgb, status, *, source, target, overlay, pose_stamp_ms=None):
        self.frames.append((rgb.copy(), status, source, target, overlay, pose_stamp_ms))
        return True


class PreviewWorkerTests(unittest.TestCase):
    def test_worker_uses_latest_color_without_read_frame(self):
        camera = FakeCamera()
        preview = FakePreview()
        overlay = PreviewOverlayState()
        worker = CameraPreviewWorker(camera, preview, overlay, fps=60)
        worker.start()
        try:
            for revision in range(1, 5):
                camera.revision = revision
                time.sleep(0.01)
            time.sleep(0.05)
        finally:
            worker.close()
        self.assertGreaterEqual(len(preview.frames), 1)
        revisions = [frame[2][0] for frame in preview.frames]
        self.assertEqual(revisions, sorted(set(revisions)))
        self.assertEqual(revisions[-1], camera.revision)

    def test_worker_forwards_pose_stamp_through_compose(self):
        camera = FakeCamera()
        preview = FakePreview()
        overlay = PreviewOverlayState()
        overlay.update(payload={"frame_stamp_ms": 1234.0}, target=None)
        worker = CameraPreviewWorker(
            camera, preview, overlay, compose=lambda rgb, ov: rgb, fps=60
        )
        worker.start()
        try:
            camera.revision = 1
            deadline = time.monotonic() + 2.0
            while not preview.frames and time.monotonic() < deadline:
                time.sleep(0.005)
        finally:
            worker.close()
        self.assertGreaterEqual(len(preview.frames), 1)
        self.assertEqual(preview.frames[-1][5], 1234.0)

    def test_worker_error_keeps_gui_alive(self):
        camera = FakeCamera()
        preview = FakePreview()
        preview.stop = threading.Event()

        def broken_compose(rgb, overlay):
            raise RuntimeError("compose boom")

        worker = CameraPreviewWorker(camera, preview, compose=broken_compose, fps=60)
        worker.start()
        try:
            camera.revision = 1
            deadline = time.monotonic() + 2.0
            while worker.alive and time.monotonic() < deadline:
                time.sleep(0.005)
        finally:
            worker.close()
        self.assertFalse(worker.alive)
        self.assertIsInstance(worker.error, RuntimeError)
        self.assertFalse(preview.stop.is_set())

    def test_overlay_state_is_cleared_without_stale_image(self):
        overlay = PreviewOverlayState()
        overlay.update(image=np.ones((2, 2, 3), dtype=np.uint8), status="Tracking")
        self.assertTrue(overlay.snapshot().visible)
        overlay.clear("Pose lost")
        state = overlay.snapshot()
        self.assertFalse(state.visible)
        self.assertIsNone(state.image)
        self.assertEqual(state.status, "Pose lost")

    def test_sparse_layer_persists_and_clears_independently(self):
        overlay = PreviewOverlayState()
        layer = (np.ones((2, 2), dtype=bool), np.zeros((2, 2, 3), dtype=np.uint8))
        overlay.update(status="Aim at the target", target=(0, 1), layer=layer)
        self.assertIs(overlay.snapshot().layer, layer)
        self.assertFalse(overlay.pose_active())
        overlay.update(status="Tracking", payload={"K": np.eye(3)})
        self.assertIs(overlay.snapshot().layer, layer)
        self.assertTrue(overlay.pose_active())
        overlay.update(status="No detection", layer=None)
        self.assertIsNone(overlay.snapshot().layer)


if __name__ == "__main__":
    unittest.main(verbosity=2)
