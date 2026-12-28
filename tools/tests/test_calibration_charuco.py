"""Offline target checks, with no ROS, CAN or camera."""
import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calibration import calibrate_eye_to_hand as cal
from calibration import calibrate_eye_to_hand_manual as manual
from calibration import charuco_board as board


def matrix(r, t):
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.array(r))[0]
    T[:3, 3] = t
    return T


def synthetic_poses(n=48, frames=15):
    rng = np.random.default_rng(674)
    X = matrix([1.6, -.5, .42], [.08, -.04, .27])
    Y = matrix([.2, -.5, -.64], [.04, -.08, .075])
    args = manual.parse_args(["--serial", "synthetic"])
    K = np.array([[495., 0., 424], [0., 495., 240], [0., 0., 1.]])
    D = np.array([-.12, .034, .001, -.002, -.014])
    grid = np.array([[x, y, 0] for y in range(1, 5) for x in range(1, 5)]) * .025
    samples = []
    for i in range(n):
        B = matrix(rng.uniform(-.55, .55, 3), rng.uniform([-.16, -.14, .42], [.06, .05, .68]))
        A = X @ B @ np.linalg.inv(Y)
        observations, poses = [], []
        for j in range(frames):
            ids = rng.permutation(16)[:12 + j % 5]
            pixels = cv2.projectPoints(grid[ids], cv2.Rodrigues(B[:3, :3])[0], B[:3, 3], K, D)[0]
            pixels += rng.normal(0, .18, pixels.shape)
            observation = {}
            result, _ = cal.detect_target(
                cv2, lambda gray: (pixels, ids), np.zeros((1, 1, 3), np.uint8),
                K, D, args, None, manual=True, observation=observation)
            if result is not None:
                observations.append(observation)
                poses.append(result[1])
        if not poses:
            raise AssertionError(f"no accepted frames at pose {i}")
        samples.append(dict(label=f"pose_{i}", T_base_ee=A, T_camera_tag=cal.average_transforms(poses),
                            frames_used=len(poses), charuco_frames=observations, camera_metadata={},
                            reprojection_error_px_median=0.2))
    return X, Y, samples


class BoardTests(unittest.TestCase):
    def setUp(self):
        self.args = manual.parse_args(["--serial", "test"])
        self.K = np.array([[650., 0, 320], [0, 650., 240], [0, 0, 1.]])
        self.D = np.zeros(5)

    def test_package_entries_keep_workspace_paths(self):
        root = Path(__file__).resolve().parents[2] / "camera_calibration"
        self.assertEqual(self.args.output_dir, root / "manual_charuco")
        self.assertEqual(cal.parse_args(["--serial", "test", "--target", "charuco"]).output_dir,
                         root / "auto_charuco")
        self.assertEqual(cal.parse_args(["--serial", "test", "--tag-size", ".038"]).output_dir, root)
        self.assertEqual(manual.parse_args(["--serial", "test", "--tag-size", ".038"]).output_dir,
                         root / "manual_ambiguity_checked")

    def test_cli(self):
        self.assertEqual(self.args.target, "charuco")
        self.assertEqual(self.args.samples, 40)
        self.assertEqual(manual.parse_args(["--serial", "test", "--samples", "8"]).samples, 8)
        self.assertEqual(self.args.output_dir.name, "manual_charuco")
        self.assertEqual(self.args.square_mm, 25)
        old = manual.parse_args(["--serial", "test", "--tag-size", ".067"])
        self.assertEqual((old.target, old.tag_id), ("apriltag", 0))
        self.assertEqual(old.samples, 12)
        for parse in (cal.parse_args, manual.parse_args):
            for invalid in (["--tag-id", "0"], ["--tag-size", ".06"],
                            ["--square-mm", "nan"], ["--square-mm", "0"]):
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    parse(["--serial", "test", "--target", "charuco", *invalid])

    def test_reject_invalid_and_narrow_views(self):
        for ids in ([], range(7), range(8), [0, 1, 1, 3, 4, 5, 9, 10], range(8, 17)):
            self.assertIsNone(board.correspondences(np.zeros((len(ids), 2)), ids, 25))

    def test_legacy_binding_and_retry_restore_native_pixel_centres(self):
        ids = np.arange(16).reshape(-1, 1)
        pixels = np.arange(32, dtype=np.float32).reshape(-1, 1, 2)
        legacy = SimpleNamespace(
            DICT_4X4_50=0, getPredefinedDictionary=Mock(return_value="dict"),
            CharucoBoard_create=Mock(return_value="board"),
            detectMarkers=Mock(side_effect=[([], None, []), ([], ids, [])]),
            interpolateCornersCharuco=Mock(return_value=(16, pixels * 2 + .5, ids)))
        fake = SimpleNamespace(aruco=legacy, resize=cv2.resize, INTER_CUBIC=cv2.INTER_CUBIC)
        detect = board.make_detector(fake, 25)
        recovered, found = detect(np.zeros((20, 20), np.uint8))
        np.testing.assert_array_equal(found, ids)
        np.testing.assert_array_equal(recovered, pixels)
        self.assertEqual(legacy.detectMarkers.call_args.args[0].shape, (40, 40))

    def test_shuffled_partial_grid_pose_in_metres(self):
        ids = np.array([14, 11, 2, 5, 6, 7, 8, 9, 0, 12])
        grid = np.array([[x, y, 0] for y in range(1, 5) for x in range(1, 5)]) * .025
        rot = np.array([.31, -.2, .05])
        trans = np.array([-.06, -.07, .57])
        pixels, _ = cv2.projectPoints(grid[ids], rot, trans, self.K, self.D)
        result, status = cal.detect_target(
            cv2, lambda gray: (pixels, ids), np.zeros((4, 4, 3), np.uint8),
            self.K, self.D, self.args, None, manual=True)
        self.assertIsNone(status)
        np.testing.assert_allclose(result[1][:3, 3], trans, atol=1e-6)
        np.testing.assert_allclose(result[1][:3, :3], cv2.Rodrigues(rot)[0], atol=1e-6)

    def test_real_detector_and_auto_capture(self):
        args = cal.parse_args(["--serial", "test", "--target", "charuco",
                               "--no-preview", "--frames-per-pose", "1"])
        self.assertEqual(args.output_dir.name, "auto_charuco")
        target, _ = board.make_board(cv2)
        render = getattr(target, "generateImage", None) or target.draw
        gray = np.full((480, 640), 255, np.uint8)
        gray[90:390, 170:470] = render((300, 300))
        detect = cal.make_target_detector(cv2, args)
        camera = Mock()
        camera.next_frame.return_value = (
            cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB), None, self.K, self.D, {})
        sample, label = cal.capture_tag_pose(camera, cv2, detect, args, "initial", None, 0)
        self.assertEqual(label, "ChArUco")
        self.assertEqual(len(sample["charuco_frames"][0]["ids"]), 16)
        np.testing.assert_allclose(sample["T_camera_tag"][:3, 3],
                                   [-.0625, -.0625, .125 * 650 / 300], atol=.002)
        np.testing.assert_allclose(sample["T_camera_tag"][:3, :3], np.eye(3), atol=.02)
        sample.update(label="initial", T_base_ee=np.eye(4))
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            args.output_dir = Path(tmp)
            cal.write_outputs(args, [sample], np.eye(4), np.eye(4), "test",
                              dict(translation_rms_m=0., rotation_rms_rad=0.), {}, {}, label)
            data = json.loads((Path(tmp) / "calibration.json").read_text())
            self.assertNotIn("tag_family", data)
            self.assertEqual(data["target"]["dictionary"], "DICT_4X4_50")
            self.assertFalse(data["independent_validation_passed"])
            raw = json.loads((Path(tmp) / "calibration_samples.json").read_text())
            self.assertEqual(raw[0]["target"], data["target"])
            self.assertEqual(raw[0]["charuco_frames"], sample["charuco_frames"])

    def test_global_reprojection_and_held_out_poses(self):
        X, Y, samples = synthetic_poses()
        fit, check = samples[:40], samples[40:]
        x, y, name, metrics, comparison = cal.solve_eye_to_hand(cv2, fit)
        report = metrics["global_reprojection"]
        self.assertTrue(report["accepted"], report)
        self.assertEqual((report["poses"], report["frames"], report["corners"]), (40, 600, 8400))
        self.assertEqual(report["rank"], 12)
        self.assertLess(report["candidate_rms_px"], report["initial_rms_px"])
        self.assertLess(report["candidate_cost"], report["initial_cost"])
        initial_x, initial_y = np.array(report["initial_T_base_camera"]), np.array(report["initial_T_ee_tag"])
        for true, before, after in ((X, initial_x, x), (Y, initial_y, y)):
            self.assertTrue(np.all(np.array(cal.transform_error(true, after)) <
                                   np.array(cal.transform_error(true, before))))
        before = cal.calibration_residuals(check, initial_x, initial_y)
        after = cal.calibration_residuals(check, x, y)
        for key in ("translation_rms_m", "rotation_rms_rad"):
            self.assertLess(after[key], before[key])
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            self.args.output_dir = Path(tmp)
            cal.write_outputs(self.args, fit, x, y, name, metrics, comparison, {}, None)
            data = json.loads((Path(tmp) / "calibration.json").read_text())
            self.assertEqual(data["global_reprojection"], report)
            self.assertTrue(data["solver"].endswith("+GLOBAL_REPROJECTION"))
            np.testing.assert_allclose(np.load(Path(tmp) / "T_base_camera.npy"), x)
            np.testing.assert_allclose(data["T_ee_tag"], y)
            self.assertFalse(data["independent_validation_passed"])

    def test_incomplete_data_keeps_seed_and_legacy_still_works(self):
        _, _, samples = synthetic_poses(12, 2)
        samples[0]["charuco_frames"].clear()
        x, y, name, metrics, _ = cal.solve_eye_to_hand(cv2, samples)
        report = metrics["global_reprojection"]
        self.assertFalse(report["accepted"])
        self.assertIn("incomplete", report["reason"])
        for sample in samples:
            sample.pop("charuco_frames")
        old_x, old_y, old_name, old_metrics, _ = cal.solve_eye_to_hand(cv2, samples)
        self.assertNotIn("global_reprojection", old_metrics)
        self.assertEqual(name, old_name)
        np.testing.assert_allclose(x, old_x)
        np.testing.assert_allclose(y, old_y)

    def test_repeated_pose_is_not_observable(self):
        from calibration.charuco_refinement import refine
        x, y, samples = synthetic_poses(1, 3)
        report = {}
        with self.assertRaisesRegex(ValueError, "full rank"):
            refine(cv2, samples * 40, x, y, report)
        self.assertLess(report["rank"], 12)

    def test_printed_board_if_pdf_renderer_available(self):
        try:
            import pypdfium2 as pdf
        except ImportError:
            self.skipTest("optional PDF rendering dependency")
        path = Path(__file__).resolve().parents[2] / "output/pdf/charuco-5x5-25mm-a4.pdf"
        with pdf.PdfDocument(str(path)) as doc:
            page = doc[0]
            np.testing.assert_allclose(np.array(page.get_size()) * 25.4 / 72, [210, 297], atol=.01)
            bitmap = page.render(scale=254/72, grayscale=True)
            gray = bitmap.to_numpy().reshape(bitmap.height, bitmap.width)
            corners, ids = board.make_detector(cv2, 25)(gray)
            np.testing.assert_array_equal(np.sort(ids.ravel()), np.arange(16))
            expected = [[425 + x * 250, 620 + y * 250] for y in range(1, 5) for x in range(1, 5)]
            np.testing.assert_allclose(corners.reshape(-1, 2)[np.argsort(ids.ravel())], expected, atol=2)
