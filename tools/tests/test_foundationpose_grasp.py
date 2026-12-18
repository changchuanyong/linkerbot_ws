"""Regression tests for U009 identity, units, frame mapping and planner routing."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import numpy.testing

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import foundationpose_grasp as perception
import grasp_pipe
import plan_pipe_grasp as planner


@unittest.skipUnless(
    perception.CONFIG.is_file(),
    f"FoundationPose config not present: {perception.CONFIG}",
)
class FoundationPoseGraspTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(perception.CONFIG.read_text(encoding="utf-8"))
        self.result = {
            "part": "dn110_u009", "class_name": "中财PVC110直弯", "class_id": 5,
            "frame_id": "gemini_color_optical_frame", "orientation_mode": "raw",
            "validation": {"accepted": True}, "stamp_ns": 123,
            "T_camera_target_m": np.eye(4).tolist(),
        }
        self.result["T_camera_target_m"][2][3] = .8

    def test_orientation_hypotheses_include_object_frame_ry180(self):
        T = np.eye(4)
        T[:3, 3] = [0.4, -0.1, 0.2]
        hypotheses = dict(perception.orientation_hypotheses(T, "auto"))
        self.assertEqual(set(hypotheses), {"raw", "ry180"})
        np.testing.assert_allclose(hypotheses["raw"], T)
        np.testing.assert_allclose(hypotheses["ry180"][:3, 3], T[:3, 3])
        np.testing.assert_allclose(hypotheses["ry180"][:3, :3],
                                   T[:3, :3] @ np.diag([-1., 1., -1.]))

    def test_default_target_offset_and_units(self):
        pose = perception.object_pose(self.result, self.config, np.eye(4), self.result["frame_id"])
        np.testing.assert_allclose(pose[:3, 3], [0, 0, .8 - .060499995], atol=1e-12)

    def test_offset_rotates_with_object_before_camera_to_base(self):
        camera_target = np.eye(4)
        camera_target[:3, :3] = planner._rpy_matrix(.6, -.3, .7)
        camera_target[:3, 3] = [.2, -.1, .9]
        base_camera = np.eye(4)
        base_camera[:3, :3] = planner._rpy_matrix(.1, .2, -.5)
        base_camera[:3, 3] = [.4, .1, .2]
        self.result["T_camera_target_m"] = camera_target.tolist()
        pose = perception.object_pose(self.result, self.config, base_camera, self.result["frame_id"])
        target_point = np.array([.04, .02, .03, 1])
        object_point = np.linalg.inv(np.array(self.config["T_target_object_m"])) @ target_point
        np.testing.assert_allclose(pose @ object_point, base_camera @ camera_target @ target_point)
        object_center = np.r_[np.mean(self.config["bounds_object_m"], axis=0), 1]
        np.testing.assert_allclose(pose @ object_center, base_camera @ camera_target @ [0, 0, 0, 1], atol=1e-8)

    def test_wrong_class_frame_orientation_and_rejected_pose_fail(self):
        for key, value in [("part", "dn110_u031"), ("class_id", 4),
                           ("class_name", "中财PVC110直接"), ("frame_id", "wrong"),
                           ("orientation_mode", "axis-stable"),
                           ("validation", {"accepted": False})]:
            with self.subTest(key=key):
                result = {**self.result, key: value}
                with self.assertRaises(ValueError):
                    perception.object_pose(result, self.config, np.eye(4), self.result["frame_id"])
        for value in [np.full((4, 4), np.nan), np.diag([-1., 1, 1, 1]), np.eye(3)]:
            with self.assertRaises(ValueError):
                perception.object_pose({**self.result, "T_camera_target_m": value},
                                       self.config, np.eye(4), self.result["frame_id"])

    def test_old_backend_can_be_selected_and_both_entrypoints_default_to_foundationpose(self):
        for module in (planner, grasp_pipe):
            self.assertEqual(module.parse_args([]).perception, "foundationpose")
            self.assertEqual(module.parse_args([]).orientation_hypothesis, "auto")
            self.assertEqual(module.parse_args(["--perception", "rgbd-cad"]).perception, "rgbd-cad")
        self.assertEqual(grasp_pipe.parse_args([]).candidate_limit, 10)
        self.assertEqual(grasp_pipe.parse_args([]).candidate_selection, "diverse")
        self.assertTrue(grasp_pipe.parse_args([]).candidate_fallback)

    def test_grasp_default_roi_tracks_configured_camera_width(self):
        self.assertEqual(grasp_pipe.default_belt_roi((640, 480)), (25, 265, 615, 445))
        self.assertEqual(grasp_pipe.default_belt_roi((848, 480)), (33, 265, 815, 445))

    def test_legacy_grasp_library_paths_resolve_to_bundled_files(self):
        self.assertEqual(
            planner.resolve_grasp_data_path("dn110mm-U009_grasp_library/library.json", "library"),
            planner.DEFAULT_LIBRARY.resolve(),
        )
        self.assertEqual(
            planner.resolve_grasp_data_path("dn110mm-U009_grasp_library/object.json", "object"),
            planner.DEFAULT_OBJECT.resolve(),
        )

    def test_wait_for_object_observation_fails_fast_on_configuration_error(self):
        def observe():
            raise ValueError("RGB-D resolution differs from the configured camera resolution")

        with self.assertRaisesRegex(ValueError, "resolution differs"):
            grasp_pipe.wait_for_object_observation(observe, timeout_s=20.0, retry_interval_s=1.0)

    def test_capture_and_child_result_share_same_frame(self):
        rgb = np.zeros((20, 30, 3), dtype=np.uint8)
        depth = np.ones((20, 30), dtype=np.float32)
        intrinsic = np.eye(3)
        meta = {"frame_id": self.result["frame_id"], "stamp_ns": 123}
        with tempfile.TemporaryDirectory() as temporary:
            python = Path(temporary) / "python"
            python.touch()
            args = SimpleNamespace(foundationpose_python=python, foundationpose_timeout=10,
                                   camera_frame=meta["frame_id"])

            def child(command, **kwargs):
                snapshot = Path(command[command.index("--input") + 1])
                with np.load(snapshot) as data:
                    np.testing.assert_array_equal(data["rgb"], rgb)
                    np.testing.assert_array_equal(data["depth_m"], depth)
                output = Path(command[command.index("--output") + 1])
                output.write_text(json.dumps(self.result), encoding="utf-8")

            with patch.object(perception, "load_config", return_value=self.config), \
                 patch.object(planner, "capture_rgbd", return_value=(rgb, depth, intrinsic, meta)), \
                 patch.object(perception.subprocess, "run", side_effect=child):
                pose, evidence, got_rgb, _, _ = perception.estimate(args, np.eye(4), {})
                self.assertEqual(evidence["perception"], "foundationpose")
                self.assertIs(got_rgb, rgb)
                self.result["stamp_ns"] = 124
                with self.assertRaisesRegex(ValueError, "captured RGB-D frame"):
                    perception.estimate(args, np.eye(4), {})

    def test_planner_main_routes_foundationpose_before_robot_connection(self):
        with tempfile.TemporaryDirectory() as temporary:
            calibration = Path(temporary) / "calibration.json"
            calibration.write_text(json.dumps({"camera": {"frame_id": self.result["frame_id"]},
                                               "T_base_camera": np.eye(4).tolist()}))
            with patch.object(perception, "estimate", side_effect=RuntimeError("inference entry reached")) as estimate, \
                 patch.object(planner, "get_rgbd_observation") as legacy:
                with self.assertRaisesRegex(RuntimeError, "inference entry reached"):
                    planner.run_plan(planner.parse_args(["--calibration", str(calibration)]))
                estimate.assert_called_once()
                legacy.assert_not_called()

    def test_model_bounds_map_to_library_bounds(self):
        cad_bounds = np.array(self.config["bounds_cad_m"])
        transform = np.array(self.config["T_object_cad_m"])
        mapped = cad_bounds @ transform[:3, :3].T + transform[:3, 3]
        np.testing.assert_allclose(mapped, self.config["bounds_object_m"], atol=1e-7)
        self.assertLess(self.config["bounds_alignment_max_error_m"], 1e-7)


if __name__ == "__main__":
    unittest.main()
