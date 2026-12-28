"""Offline tests: no ROS, camera, CAN interface or GUI required."""
import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch, Mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calibration import calibrate_eye_to_hand as calibration


class PreviewTests(unittest.TestCase):
    def test_rgbd_layout_and_invalid_depth(self):
        rgb = np.zeros((120, 320, 3), dtype=np.uint8)
        rgb[:, :, 0] = 120  # RGB red -> BGR red after conversion
        depth = np.ones((120, 320), dtype=np.float32)
        depth[100, :5] = [0, -1, np.nan, np.inf, -np.inf]
        original_rgb = rgb.copy()
        result = calibration.draw_rgbd_preview(
            cv2, rgb, depth, None, 'preview', 0, 0, detection_enabled=False
        )
        self.assertEqual(result.shape, (120, 640, 3))
        self.assertEqual(result.dtype, np.uint8)
        np.testing.assert_array_equal(result[100, 0], [0, 0, 120])
        np.testing.assert_array_equal(result[100, 320:325], np.zeros((5, 3)))
        self.assertTrue(result[100, 330:].any())
        np.testing.assert_array_equal(rgb, original_rgb)

    def test_calibration_still_requires_tag_size(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                calibration.parse_args(['--serial', 'test', '--check-only'])
            with self.assertRaises(SystemExit):
                calibration.parse_args(['--serial', 'test', '--preview-only', '--no-preview'])
        args = calibration.parse_args(['--serial', 'test', '--preview-only'])
        self.assertIsNone(args.tag_size)

    def test_preview_bypasses_detector_and_arm_import(self):
        args = calibration.parse_args(['--serial', 'test', '--preview-only'])
        camera = Mock()
        camera.next_frame.return_value = (
            np.zeros((120, 320, 3), dtype=np.uint8),
            np.ones((120, 320), dtype=np.float32), None, None, {},
        )
        with patch.object(calibration, 'OrbbecCamera', return_value=camera), \
                patch.object(calibration, 'make_apriltag_detector') as detector, \
                patch.dict(sys.modules, {'linkerbot_arm': None}), \
                patch.object(cv2, 'imshow') as show, \
                patch.object(cv2, 'waitKey', return_value=ord('q')), \
                patch.object(cv2, 'destroyAllWindows') as destroy:
            self.assertEqual(calibration.run(args), 0)
            detector.assert_not_called()
            show.assert_called_once()
            camera.close.assert_called_once()
            destroy.assert_called_once()

    def test_manual_pnp_selector_rejects_near_tied_distinct_square_poses(self):
        first = np.eye(4)
        second = np.eye(4)
        angle = np.deg2rad(30.0)
        second[:3, :3] = [[np.cos(angle), -np.sin(angle), 0],
                          [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
        candidates = [
            (0.20, -100.0, 0, first, np.zeros((4, 2))),
            (0.24, -100.0, 0, second, np.zeros((4, 2))),
        ]
        selected, message = calibration.select_apriltag_pose_candidate(candidates)
        self.assertIsNone(selected)
        self.assertIn("ambiguous", message)

    def test_manual_pnp_selector_accepts_clear_best_or_equivalent_pose(self):
        first = np.eye(4)
        different = np.eye(4)
        different[:3, 3] = [0.02, 0, 0]
        candidates = [
            (0.10, -100.0, 0, first, np.zeros((4, 2))),
            (0.40, -100.0, 0, different, np.zeros((4, 2))),
        ]
        selected, message = calibration.select_apriltag_pose_candidate(candidates)
        self.assertIsNotNone(selected)
        self.assertIsNone(message)
        self.assertEqual(selected[2], 0.10)

    def test_legacy_apriltag_detector_uses_non_crashing_defaults(self):
        aruco = cv2.aruco
        if hasattr(aruco, 'ArucoDetector'):
            self.skipTest('legacy OpenCV binding regression test')
        detect = calibration.make_apriltag_detector(cv2)
        blank = np.zeros((480, 640), dtype=np.uint8)
        self.assertIsNone(detect(blank)[1])
        dictionary = aruco.getPredefinedDictionary(aruco.DICT_APRILTAG_36h11)
        marker = np.zeros((300, 300), dtype=np.uint8)
        aruco.drawMarker(dictionary, 7, 300, marker, 1)
        image = np.full((480, 640), 255, dtype=np.uint8)
        image[90:390, 170:470] = marker
        ids = detect(np.ascontiguousarray(image))[1]
        self.assertIsNotNone(ids)
        self.assertEqual(int(ids[0, 0]), 7)

    def test_calibration_shows_rgbd_before_calling_detector(self):
        args = calibration.parse_args(['--serial', 'test', '--tag-size', '.04'])
        args.frames_per_pose = 1
        camera = Mock()
        camera.next_frame.return_value = (
            np.zeros((120, 160, 3), dtype=np.uint8),
            np.ones((120, 160), dtype=np.float32), None, None, {},
        )
        events = []
        with patch.object(calibration, 'draw_rgbd_preview', return_value=np.zeros((2, 2, 3))), \
                patch.object(cv2, 'imshow', side_effect=lambda *a: events.append('show')), \
                patch.object(cv2, 'waitKey', side_effect=lambda *a: events.append('pump') or -1), \
                patch.object(calibration, 'detect_apriltag_pose',
                             side_effect=lambda *a: events.append('detect') or None):
            result, _tag_id = calibration.capture_tag_pose(
                camera, cv2, Mock(), args, 'initial', None, 0
            )
        self.assertIsNone(result)
        self.assertEqual(events[:3], ['show', 'pump', 'detect'])

    def test_capture_filters_detection_and_preview_but_saves_raw_rgb(self):
        rgb = np.zeros((16, 16, 3), dtype=np.uint8)
        rgb[8, 8] = 255
        depth = np.ones((16, 16), dtype=np.float32)
        for extra in ([], ['--no-rgb-denoise']):
            with self.subTest(extra=extra):
                args = calibration.parse_args([
                    '--serial', 'test', '--tag-size', '.04', '--frames-per-pose', '1', *extra,
                ])
                camera = Mock()
                camera.next_frame.return_value = (rgb, depth, None, None, {})
                with patch.object(calibration, 'detect_apriltag_pose', return_value=(
                        0, np.eye(4), .1, np.zeros((4, 2)))) as detect, \
                        patch.object(calibration, 'draw_rgbd_preview') as preview, \
                        patch.object(cv2, 'imshow'), patch.object(cv2, 'waitKey', return_value=-1):
                    result, _ = calibration.capture_tag_pose(camera, cv2, Mock(), args, 'initial', 0, 0)
                detected_rgb = detect.call_args.args[2]
                if extra:
                    self.assertIs(detected_rgb, rgb)
                else:
                    np.testing.assert_array_equal(detected_rgb, cv2.GaussianBlur(rgb, (3, 3), sigmaX=.65))
                    self.assertLess(detected_rgb[8, 8, 0], rgb[8, 8, 0])
                for call in preview.call_args_list:
                    self.assertIs(call.args[1], detected_rgb)
                    self.assertIs(call.args[2], depth)
                self.assertIs(result['rgb'], rgb)

    def test_preview_cleans_up_on_frame_error(self):
        args = calibration.parse_args(['--serial', 'test', '--preview-only'])
        camera = Mock()
        camera.next_frame.side_effect = TimeoutError('no frames')
        with patch.object(calibration, 'OrbbecCamera', return_value=camera), \
                patch.object(cv2, 'destroyAllWindows') as destroy:
            with self.assertRaises(TimeoutError):
                calibration.run_preview_only(args, cv2)
            camera.close.assert_called_once()
            destroy.assert_called_once()


if __name__ == '__main__':
    unittest.main()
