"""Offline checks for CLI defaults, import safety and shared motion helpers."""

import contextlib
import io
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import grasp_motion
import grasp_observations
import grasp_pipe


class GraspEntryTests(unittest.TestCase):
    def test_defaults_and_compatibility(self):
        args = grasp_pipe.parse_args([])
        self.assertFalse(args.execute)
        self.assertTrue(args.dynamic_scene)
        self.assertEqual(args.perception, "foundationpose")
        self.assertEqual((args.width, args.height, args.fps), (848, 480, 30))
        self.assertIs(grasp_pipe.estimate_two_frame_motion, grasp_motion.estimate_two_frame_motion)
        self.assertIs(grasp_pipe.estimate_fast_object_pose, grasp_observations.estimate_fast_object_pose)

    def test_capture_wrapper_import_help_and_invalid_options_are_inert(self):
        cv = Mock()
        original = cv.imshow, cv.waitKey
        with patch.dict(sys.modules, cv2=cv), patch.object(grasp_pipe, "run") as run:
            wrapper = runpy.run_path(str(TOOLS / "run_grasp_execute.py"))
            for option, code in [("--help", 0), ("--unknown", 2)]:
                with (
                    contextlib.redirect_stdout(io.StringIO()),
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    with self.assertRaises(SystemExit) as result:
                        wrapper["main"]([option])
                self.assertEqual(result.exception.code, code)
            run.assert_not_called()
            self.assertEqual((cv.imshow, cv.waitKey), original)

    def test_capture_wrapper_restores_preview_on_error(self):
        cv = Mock()
        original = cv.imshow, cv.waitKey

        def fake_run(args):
            self.assertTrue(args.execute)
            self.assertEqual(args.calibration, TOOLS.parent / "camera_calibration/calibration.json")
            self.assertEqual(args.settle_timeout, 8)
            self.assertEqual(cv.waitKey(1), ord("q"))
            raise RuntimeError("simulated failure")

        with (
            patch.dict(sys.modules, cv2=cv),
            patch.object(grasp_pipe, "run", fake_run),
            patch("grasp_camera.prepare_environment"),
        ):
            wrapper = runpy.run_path(str(TOOLS / "run_grasp_execute.py"))
            with self.assertRaisesRegex(RuntimeError, "simulated failure"):
                wrapper["main"]([])
        self.assertEqual((cv.imshow, cv.waitKey), original)

    def test_sensor_time_requires_two_valid_stamps(self):
        first = (None, {"stamp_ns": 1_000_000_000})
        second = (None, {"stamp_ns": 1_250_000_000})
        self.assertEqual(grasp_motion.frame_interval(first, second, 8, 11), (0.25, "rgbd_stamp_ns"))
        for stamp in (None, 0, -1, "bad"):
            missing = (None, {"stamp_ns": stamp})
            for pair in [(missing, second), (first, missing)]:
                self.assertEqual(grasp_motion.frame_interval(*pair, 8, 11), (3, "wall_clock_fallback"))

    def test_custom_axis_and_millimeter_thresholds(self):
        args = SimpleNamespace(
            conveyor_axis="x",
            conveyor_direction=-1,
            min_motion_speed_mm_s=10,
            max_cross_axis_speed_mm_s=6,
        )
        classify = grasp_motion.classify_belt_motion
        self.assertEqual(classify(args, [-0.009, 0, 0])["state"], "static")
        self.assertEqual(classify(args, [-0.012, 0.005, 0])["state"], "moving")
        with self.assertRaises(RuntimeError):
            classify(args, [-0.012, 0.007, 0])
        with self.assertRaises(RuntimeError):
            classify(args, [0.012, 0, 0])


class GraspPlanningTests(unittest.TestCase):
    """Exercise the actual U009 geometry and selection, with no SDK or robot."""

    def setUp(self):
        self.args = grasp_pipe.parse_args(
            [
                "--candidate-limit",
                "1",
                "--intercept-palm-xy",
                "4",
                "5",
                ".04",
                ".16",
                "--intercept-max-time",
                "20",
            ]
        )
        self.library = json.loads(self.args.library.read_text(encoding="utf-8"))
        self.object_data = json.loads(self.args.object.read_text(encoding="utf-8"))
        self.pose = np.eye(4)
        self.pose[:3, 3] = [0.38, -0.1, 0.01]
        self.success = (0, [0.0] * 7, 0.0, 0.0, 0)

    def plan(self, speed):
        with patch("time.monotonic", return_value=10):
            return grasp_pipe.plan_library_grasp(
                self.args,
                None,
                SimpleNamespace(from_list=list),
                [0.0] * 7,
                None,
                self.pose,
                self.library,
                self.object_data,
                [0, speed, 0],
                self.pose,
            )

    def test_stationary_belt_ignores_corridor_and_widens_after_first_failure(self):
        with patch.object(grasp_pipe.goto, "_solve_ik", side_effect=[None] + [self.success] * 3):
            row, diagnostics, size, _ = self.plan(0)
        self.assertEqual(size, len(self.library["candidates"]))
        self.assertEqual(diagnostics["tested"], 2)
        self.assertEqual(diagnostics["pregrasp_ik_fail"], 1)
        self.assertEqual(row[-2:], (0.0, None))

    def test_moving_belt_relaxes_only_cross_axis_when_corridor_is_empty(self):
        with patch.object(grasp_pipe.goto, "_solve_ik", return_value=self.success):
            row, diagnostics, _, _ = self.plan(0.025)
        self.assertEqual(diagnostics["tested"], 1)
        self.assertLess(row[3][0, 3], 4)
        self.assertIsNotNone(row[-1])
        self.args.intercept_palm_xy = [4, 5, 8, 9]
        with patch.object(grasp_pipe.goto, "_solve_ik") as solver:
            with self.assertRaisesRegex(RuntimeError, "XY"):
                self.plan(0.025)
            solver.assert_not_called()
