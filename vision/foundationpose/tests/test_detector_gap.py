"""Regression checks for temporary detector loss in the cascade."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/fdpose_perception"))
from fdpose_perception.recording import Recorder
from fdpose_perception.tracking import PosePipeline


class DetectorGapTests(unittest.TestCase):
    def run_case(self, detections, accepted, *, times=None, grace=1.2):
        initial = np.eye(4)
        initial[2, 3] = 0.75
        rgb = np.zeros((100, 100, 3), dtype=np.uint8)
        depth = np.full(rgb.shape[:2], 0.75, dtype=np.float32)
        box = np.array([20, 20, 70, 70])
        session = Mock(confirmed_pose=initial)
        session.track.return_value = initial
        detector = Mock()
        detector.predict.side_effect = [
            None if not seen else (box, 0.95, None) for seen in detections
        ]
        validate = Mock(
            side_effect=lambda pose, candidate, z: {"accepted": candidate is not None and accepted}
        )
        pipeline = PosePipeline(
            session,
            detector,
            Mock(),
            np.zeros((8, 3)),
            np.eye(3),
            validate,
            init_width=100,
            est_refine_iter=3,
            detector_grace_s=grace,
        )
        pipeline.seek = Mock(
            side_effect=[(initial, rgb, 1, 33, 0, {"accepted": True}, "register"), None]
        )
        ui = SimpleNamespace(
            read_frame=Mock(
                side_effect=[(rgb, depth, i, 33 * i) for i in range(2, len(detections) + 2)]
            ),
            present=Mock(return_value=True),
            emit=Mock(),
            closed=lambda: False,
            interactive=False,
        )
        publish = Mock()
        recorder = Recorder(None, np.eye(4), publish=publish)
        with patch(
            "fdpose_perception.tracking.time.monotonic",
            side_effect=iter(times) if times else None,
            return_value=100.0,
        ):
            pipeline.run(ui, recorder, frames=1, warmup_frames=0)
        return (
            session,
            pipeline,
            recorder,
            publish,
            [call.args[0]["event"] for call in ui.emit.call_args_list],
        )

    def test_single_or_multiple_missed_checks_resume_without_registering(self):
        session, pipeline, recorder, publish, events = self.run_case([False, False, True], True)
        self.assertEqual(
            [call.kwargs["recover"] for call in session.track.call_args_list], [False, True, True]
        )
        self.assertEqual(events, ["detector_gap_started", "detector_gap_recovered"])
        pipeline.seek.assert_called_once()
        session.tracking_lost.assert_not_called()
        self.assertEqual((recorder.registrations, recorder.recoveries, recorder.resets), (1, 1, 0))
        self.assertEqual(publish.call_count, 2)  # Initial pose and revalidated pose only.

    def test_reappearing_target_still_requires_valid_pose(self):
        session, _, recorder, publish, events = self.run_case([False, True], False)
        self.assertEqual(events, ["detector_gap_started", "tracking_lost"])
        session.tracking_lost.assert_called_once()
        self.assertEqual(recorder.resets, 1)
        self.assertEqual(publish.call_count, 1)

    def test_persistent_loss_expires_and_enters_normal_fallback(self):
        session, _, recorder, publish, events = self.run_case(
            [False, False], False, times=[10, 12, 12]
        )
        self.assertEqual(events, ["detector_gap_started", "detector_gap_expired", "tracking_lost"])
        session.tracking_lost.assert_called_once()
        self.assertEqual(recorder.resets, 1)
        self.assertEqual(publish.call_count, 1)

    def test_grace_can_be_disabled(self):
        session, _, _, publish, events = self.run_case([False], False, grace=0)
        self.assertEqual(events, ["tracking_lost"])
        session.tracking_lost.assert_called_once()
        self.assertEqual(publish.call_count, 1)
