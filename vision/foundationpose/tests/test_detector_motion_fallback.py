"""Regression checks for detector fallback when a moving pipe leaves its predicted box."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/fdpose_perception"))
from fdpose_perception.adapters.pipe_yolo_convnext import PipeYoloConvNeXtDetector


class DetectorMotionFallbackTests(unittest.TestCase):
    def make_detector(self):
        detector = object.__new__(PipeYoloConvNeXtDetector)
        detector.names = [f"class-{index}" for index in range(8)]
        detector.class_id = 5
        detector.classifier_threshold = 0.0
        detector.yolo_confidence = 0.60
        detector.edge_margin = 64
        detector.reference_box = np.array([50, 50, 100, 100], dtype=float)
        detector.classifier = SimpleNamespace(
            names=detector.names,
            size=8,
            max_batch=16,
            meta={
                "crop_padding": 0.08,
                "pad_value": 114,
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
            },
        )
        detector.last_info = {}
        return detector

    def test_moved_target_falls_back_to_unrestricted_lower_confidence_candidates(self):
        detector = self.make_detector()
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        stale_candidate = {
            "box": np.array([55, 55, 95, 95], dtype=float),
            "yolo_class_id": 0,
            "yolo_confidence": 0.92,
        }
        moved_candidate = {
            "box": np.array([205, 90, 290, 185], dtype=float),
            "yolo_class_id": 0,
            "yolo_confidence": 0.41,
        }
        stats = {"confidence_candidate_count": 1, "edge_candidate_count": 1}
        detector.classifier.predict = Mock(
            side_effect=[
                np.array([[8, 0, 0, 0, 0, 0, 0, 0]], dtype=np.float32),
                np.array([[0, 0, 0, 0, 0, 9, 0, 0]], dtype=np.float32),
            ]
        )

        with patch.object(
            detector,
            "_yolo_candidates",
            side_effect=[
                ([stale_candidate], 4.0, {**stats, "reference_candidate_count": 1}),
                ([moved_candidate], 5.0, {**stats, "reference_candidate_count": 1}),
            ],
        ) as yolo:
            result = detector.predict(image)

        self.assertIsNotNone(result)
        np.testing.assert_array_equal(result[0], moved_candidate["box"])
        self.assertGreater(result[1], 0.99)
        self.assertEqual(yolo.call_count, 2)
        self.assertEqual(yolo.call_args.kwargs, {"use_reference": False, "edge_margin": 0})
        self.assertEqual(detector.last_info["classifier_class_name"], "class-5")
        self.assertTrue(detector.last_info["fallback_used"])
        self.assertEqual(detector.last_info["fallback_confidence"], 0.35)
        self.assertEqual(detector.last_info["initial_accepted_count"], 0)

    def test_no_spatial_gate_does_not_repeat_a_clean_detection(self):
        detector = self.make_detector()
        detector.reference_box = None
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        target = {
            "box": np.array([110, 70, 180, 160], dtype=float),
            "yolo_class_id": 5,
            "yolo_confidence": 0.91,
        }
        detector.classifier.predict = Mock(
            return_value=np.array([[0, 0, 0, 0, 0, 8, 0, 0]], dtype=np.float32)
        )
        with patch.object(
            detector,
            "_yolo_candidates",
            return_value=([target], 4.0, {"confidence_candidate_count": 1}),
        ) as yolo:
            self.assertIsNotNone(detector.predict(image))
        yolo.assert_called_once()
        self.assertNotIn("fallback_used", detector.last_info)


if __name__ == "__main__":
    unittest.main()
