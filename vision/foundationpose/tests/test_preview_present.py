"""Latest-only submission, stats rings and update-tuple tests without Tk/ROS."""

import multiprocessing as mp
import queue
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/fdpose_perception"))
from fdpose_perception.preview import (
    GeminiPreview,
    PreviewOverlay,
    _POSE_AGE,
    _RING,
    _STATS_LEN,
    _SUBMIT_AGE,
    _put_latest,
    _ring_stats,
)


def make_stub():
    stub = SimpleNamespace()
    stub.closed = False
    stub.selected = lambda: (0, 0)
    stub.updates = queue.Queue(maxsize=1)
    stub.submitted = mp.Value("q", 0)
    stub.queue_drops = mp.Value("q", 0)
    stub.stats = mp.Array("d", _STATS_LEN)
    with stub.stats.get_lock():
        stub.stats[:] = [float("nan")] * _STATS_LEN
        stub.stats[0] = 0.0
        stub.stats[1] = 0.0
    stub.shared_frame = None
    stub.frame_shape = None
    stub.frame_lock = None
    return stub


class PutLatestTests(unittest.TestCase):
    def test_places_into_empty_queue(self):
        q = queue.Queue(maxsize=1)
        placed, dropped = _put_latest(q, "a")
        self.assertTrue(placed)
        self.assertFalse(dropped)
        self.assertEqual(q.get_nowait(), "a")

    def test_evicts_stale_item_when_full(self):
        q = queue.Queue(maxsize=1)
        q.put_nowait("old")
        placed, dropped = _put_latest(q, "new")
        self.assertTrue(placed)
        self.assertTrue(dropped)
        self.assertEqual(q.get_nowait(), "new")
        self.assertTrue(q.empty())


class RingStatsTests(unittest.TestCase):
    def test_filters_nan_sentinels(self):
        stats = _ring_stats([float("nan"), 10.0, 20.0, 30.0, float("nan")])
        self.assertEqual(stats["p50"], 20.0)
        self.assertEqual(stats["max"], 30.0)
        self.assertAlmostEqual(stats["p95"], 29.0)

    def test_empty_ring_returns_none(self):
        self.assertIsNone(_ring_stats([float("nan")] * 8))

    def test_negative_values_are_kept_for_clock_diagnosis(self):
        stats = _ring_stats([-5.0, 5.0])
        self.assertEqual(stats["max"], 5.0)
        self.assertEqual(stats["p50"], 0.0)


class PresentTupleTests(unittest.TestCase):
    def test_present_camera_tuple_carries_stamp_and_ages(self):
        stub = make_stub()
        rgb = np.zeros((4, 6, 3), dtype=np.uint8)
        stamp = time.time() * 1000.0 - 40.0
        pose_stamp = stamp - 30.0
        overlay = PreviewOverlay(payload={"frame_stamp_ms": pose_stamp})
        ok = GeminiPreview.present_camera(
            stub, rgb, "Tracking", source=(1, stamp), target=(0, 0), overlay=overlay
        )
        self.assertTrue(ok)
        target, caption, image, stamp_ms = stub.updates.get_nowait()
        self.assertEqual(target, (0, 0))
        self.assertEqual(stamp_ms, stamp)
        self.assertIsNotNone(image)
        with stub.stats.get_lock():
            submit_age = stub.stats[_SUBMIT_AGE + 1 % _RING]
            pose_age = stub.stats[_POSE_AGE + 1 % _RING]
        self.assertGreaterEqual(submit_age, 35.0)
        self.assertGreaterEqual(pose_age, 65.0)

    def test_present_camera_drops_stale_frame_when_full(self):
        stub = make_stub()
        rgb = np.zeros((4, 6, 3), dtype=np.uint8)
        GeminiPreview.present_camera(stub, rgb, source=(1, 1.0), target=(0, 0))
        GeminiPreview.present_camera(stub, rgb, source=(2, 2.0), target=(0, 0))
        self.assertEqual(stub.queue_drops.value, 1)
        _, _, _, stamp_ms = stub.updates.get_nowait()
        self.assertEqual(stamp_ms, 2.0)

    def test_present_tuple_matches_display_arity(self):
        stub = make_stub()
        stub.source = (7, 123.0)
        bgr = np.zeros((4, 6, 3), dtype=np.uint8)
        ok = GeminiPreview.present(stub, bgr, "Tracking", target=(0, 0))
        self.assertTrue(ok)
        target, caption, image, stamp_ms = stub.updates.get_nowait()
        self.assertEqual(target, (0, 0))
        self.assertEqual(stamp_ms, 123.0)
        self.assertEqual(image.shape, (4, 6, 3))


if __name__ == "__main__":
    unittest.main(verbosity=2)
