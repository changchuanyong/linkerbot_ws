"""Tests for RGB-D conveyor motion estimation."""
import types
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import grasp_pipe


class GraspPipeMotionTests(unittest.TestCase):
    def test_conveyor_motion_reports_horizontal_and_3d_speed(self):
        first = np.eye(4)
        second = np.eye(4)
        second[:3, 3] = [0.02, -0.01, 0.004]
        metrics = grasp_pipe.conveyor_motion_metrics(first, second, 0.2)

        np.testing.assert_allclose(metrics["displacement_base_m"], [0.02, -0.01, 0.004])
        np.testing.assert_allclose(metrics["velocity_world_m_s"], [0.1, -0.05, 0.02])
        self.assertAlmostEqual(metrics["conveyor_speed_xy_m_s"], np.hypot(.1, .05))
        self.assertEqual(metrics["dominant_belt_axis"], "x")

    def test_conveyor_velocity_accepts_negative_x_motion(self):
        result = grasp_pipe.classify_conveyor_velocity(
            np.array([-0.05, 0.002, 0.001]),
            conveyor_axis="x", conveyor_direction=-1)
        self.assertEqual(result["state"], "moving")
        self.assertAlmostEqual(result["axis_speed_m_s"], 0.05)

    def test_conveyor_velocity_accepts_positive_y_motion(self):
        result = grasp_pipe.classify_conveyor_velocity(
            np.array([-0.00144, 0.02205, 0.00197]))
        self.assertEqual(result["state"], "moving")
        self.assertEqual(result["axis"], "y")
        self.assertAlmostEqual(result["axis_speed_m_s"], 0.02205)

    def test_conveyor_velocity_rejects_large_cross_axis_motion(self):
        with self.assertRaisesRegex(RuntimeError, "方向与传送带不一致"):
            grasp_pipe.classify_conveyor_velocity(
                np.array([0.02205, -0.00144, 0.00197]))

    def test_conveyor_velocity_treats_small_noise_as_static(self):
        result = grasp_pipe.classify_conveyor_velocity(
            np.array([-0.001, 0.003, 0.002]))
        self.assertEqual(result["state"], "static")

    def test_interception_wait_accounts_for_cartesian_approach(self):
        first = np.eye(4)
        second = np.eye(4)
        second[0, 3] = .08
        self.assertAlmostEqual(
            grasp_pipe.estimate_cartesian_motion_seconds(
                first, second, .04, .30),
            2.0,
        )
        self.assertAlmostEqual(
            grasp_pipe.interception_wait_seconds(
                contact_deadline=10.0,
                approach_seconds=2.0,
                now=5.0,
                safety_margin=.25),
            2.75,
        )
        self.assertEqual(
            grasp_pipe.interception_wait_seconds(
                contact_deadline=5.0,
                approach_seconds=2.0,
                now=6.0),
            0.0,
        )

    def test_cad_fit_gate_rejects_bbox_touching_roi_edge(self):
        args = types.SimpleNamespace(
            width=848, height=480, belt_roi=None, object_edge_margin=12.0)
        self.assertFalse(grasp_pipe.object_bbox_is_interior(
            args, {"component_bbox_xywh": [749, 291, 66, 66]}))
        self.assertFalse(grasp_pipe.object_bbox_is_interior(
            args, {"component_bbox_xywh": [38, 278, 76, 67]}))
        self.assertTrue(grasp_pipe.object_bbox_is_interior(
            args, {"component_bbox_xywh": [300, 300, 76, 67]}))

    def test_dynamic_motion_uses_fast_center_and_preserves_cad_pose(self):
        first_pose = np.eye(4)
        first_pose[:3, :3] = np.diag([1.0, -1.0, -1.0])
        second_fast_pose = np.eye(4)
        first = (first_pose, {
            "stamp_ns": 2_000_000_000,
            "component_center_base_m": [0.10, 0.20, 0.30],
        }, "first-rgb", None, None, {"surface_rms_m": 0.001})
        second = (second_fast_pose, {
            "stamp_ns": 2_200_000_000,
            "component_center_base_m": [0.08, 0.20, 0.30],
        }, "second-rgb", None, None, None)
        args = types.SimpleNamespace(
            dynamic_scene=True,
            motion_observation_interval=0.0,
            max_object_speed=0.5,
            conveyor_axis="x",
            conveyor_direction=-1,
        )
        calls = iter((first, second))
        observed, velocity, latest, dt = grasp_pipe.estimate_two_frame_motion(
            args, lambda: next(calls), lambda: next(calls))

        self.assertAlmostEqual(dt, 0.2)
        np.testing.assert_allclose(velocity, [-0.1, 0.0, 0.0])
        # The first CAD orientation is retained; only its translation follows
        # the fast component-center displacement.
        np.testing.assert_allclose(observed[:3, :3], first_pose[:3, :3])
        np.testing.assert_allclose(observed[:3, 3], [-0.02, 0.0, 0.0])
        self.assertEqual(latest[2], "second-rgb")
        self.assertEqual(latest[5], first[5])

    def test_rgbd_fast_pose_uses_pca_and_support_plane_without_registration(self):
        # A rectangular component with its long axis at +30 degrees.  The
        # object model is deliberately tiny and synthetic; the test checks
        # the constrained pose construction, not the U009 mesh itself.
        angle = np.deg2rad(30.0)
        axis = np.array([np.cos(angle), np.sin(angle)])
        lateral = np.array([-axis[1], axis[0]])
        u = np.linspace(-.08, .08, 20)
        v = np.linspace(-.025, .025, 8)
        points_xy = np.array([
            [.30, -.10] + uu * axis + vv * lateral
            for uu in u for vv in v
        ])
        points = np.column_stack((points_xy, np.full(len(points_xy), .22)))
        evidence = {
            "plane_point_base_m": [0.0, 0.0, .10],
        }
        object_data = {
            "bounds_object_m": [[-.08, -.03, 0.0], [.08, .03, .10]],
        }
        model_vertices = np.array([
            [x, y, z]
            for x in (-.08, .08)
            for y in (-.03, .03)
            for z in (0.0, .10)
        ])
        transform, result = grasp_pipe.estimate_fast_object_pose(
            points, evidence, object_data, np.eye(4),
            model_vertices=model_vertices, resting_roll_deg=0.0,
            min_pca_ratio=1.1)

        self.assertAlmostEqual(result["fast_pose_yaw_deg"], 30.0, places=5)
        self.assertGreater(result["fast_pose_pca_ratio"], 1.1)
        self.assertEqual(result["fast_pose_support_source"], "fitted_belt_plane")
        np.testing.assert_allclose(transform[:3, 3], [.30, -.10, .101], atol=1e-8)
        np.testing.assert_allclose(transform[:3, :3][:2, 0], axis, atol=1e-8)

    def test_alternate_fast_yaw_preserves_object_center(self):
        object_data = {"bounds_object_m": [[-0.1, -0.05, 0.0], [0.1, 0.05, 0.2]]}
        transform = np.eye(4)
        transform[:3, :3] = grasp_pipe._yaw_rotation(np.deg2rad(35.0))
        transform[:3, 3] = [0.4, -0.2, -0.5]
        alternate = grasp_pipe.alternate_fast_yaw_pose(transform, object_data)
        center = np.mean(object_data["bounds_object_m"], axis=0)
        np.testing.assert_allclose(
            transform[:3, :3] @ center + transform[:3, 3],
            alternate[:3, :3] @ center + alternate[:3, 3],
        )
        np.testing.assert_allclose(
            alternate[:3, :3],
            grasp_pipe._yaw_rotation(np.deg2rad(215.0)) @ grasp_pipe._x_rotation(0.0),
            atol=1e-12,
        )

    def test_two_frame_motion_rejects_stale_second_frame(self):
        first_pose = np.eye(4)
        second_pose = np.eye(4)
        second_pose[0, 3] = -0.02
        first = (first_pose, {"stamp_ns": 1_000_000_000}, None, None, None, None)
        second = (second_pose, {"stamp_ns": 4_000_000_000}, None, None, None, None)
        args = types.SimpleNamespace(
            dynamic_scene=True,
            motion_observation_interval=0.0,
            max_object_speed=0.5,
            max_motion_interval=2.0,
        )
        observations = iter((first, second))
        with self.assertRaisesRegex(RuntimeError, "间隔过长"):
            grasp_pipe.estimate_two_frame_motion(args, lambda: next(observations))

    def test_two_frame_motion_uses_rgbd_sensor_timestamps(self):
        first_pose = np.eye(4)
        second_pose = np.eye(4)
        second_pose[0, 3] = -0.02
        first = (first_pose, {"stamp_ns": 1_000_000_000}, None, None, None, None)
        second = (second_pose, {"stamp_ns": 1_200_000_000}, None, None, None, None)
        args = types.SimpleNamespace(
            dynamic_scene=True,
            motion_observation_interval=0.0,
            max_object_speed=0.5,
            conveyor_axis="x",
            conveyor_direction=-1,
        )
        observations = iter((first, second))
        _, velocity, latest, dt = grasp_pipe.estimate_two_frame_motion(
            args, lambda: next(observations))

        self.assertAlmostEqual(dt, 0.2)
        np.testing.assert_allclose(velocity, [-0.1, 0.0, 0.0])
        self.assertEqual(latest[1]["motion_timing_source"], "rgbd_stamp_ns")
        self.assertAlmostEqual(latest[1]["conveyor_speed_xy_mm_s"], 100.0)

    def test_speed_only_requires_rgbd_cad(self):
        with self.assertRaises(SystemExit):
            grasp_pipe.parse_args(["--measure-conveyor-speed"])
        args = grasp_pipe.parse_args([
            "--measure-conveyor-speed", "--speed-monitor", "--perception", "rgbd-cad",
        ])
        self.assertTrue(args.measure_conveyor_speed)
        self.assertTrue(args.speed_monitor)
        self.assertTrue(args.dynamic_scene)
        self.assertEqual(args.conveyor_axis, "y")
        self.assertEqual(args.conveyor_direction, 1)
        fast = grasp_pipe.parse_args([
            "--measure-conveyor-speed", "--perception", "rgbd-fast",
        ])
        self.assertEqual(fast.perception, "rgbd-fast")
        # PCA gives an unsigned long axis.  U009's library object X axis is
        # the opposite representative of that axis, so the production default
        # must resolve the 180-degree ambiguity.
        self.assertAlmostEqual(fast.fast_yaw_offset_deg, 180.0)

    def test_dynamic_intercept_timing_options_have_safe_defaults(self):
        args = grasp_pipe.parse_args([])
        self.assertAlmostEqual(args.intercept_safety_margin, .10)
        self.assertAlmostEqual(args.intercept_late_tolerance, .50)

    def test_wait_for_object_can_wait_indefinitely(self):
        attempts = iter((RuntimeError("empty belt"), "visible"))

        def observe():
            result = next(attempts)
            if isinstance(result, Exception):
                raise result
            return result

        self.assertEqual(
            grasp_pipe.wait_for_object_observation(
                observe, None, 0.001, verbose=False),
            "visible",
        )


if __name__ == "__main__":
    unittest.main()
