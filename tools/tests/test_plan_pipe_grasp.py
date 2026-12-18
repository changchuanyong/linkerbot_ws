"""Unit tests for the read-only pipe grasp planner geometry helpers."""
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plan_pipe_grasp as planner


class PlannerGeometryTests(unittest.TestCase):
    def test_diverse_shortlist_balances_grasp_mode_and_mouth(self):
        candidates = []
        modes = ("four_inside_thumb_outside", "thumb_inside_four_outside")
        mouths = ("left", "right")
        for mode_index, mode in enumerate(modes):
            for mouth_index, mouth in enumerate(mouths):
                for index in range(8):
                    candidates.append({
                        "candidate_id": f"{mode_index}_{mouth_index}_{index}",
                        "grasp_mode": mode,
                        "mouth_id": mouth,
                        "position_object_m": [
                            .03 * index, .02 * mouth_index, .01 * mode_index,
                        ],
                        "quaternion_object_wxyz": [1., 0., 0., 0.],
                        "yaw_validation": {"all_passed": True, "passed": 3},
                        "lift_test": {"min_hold_lift_m": .1},
                    })
        selected = planner.select_grasp_candidates(candidates, 8, strategy="diverse")
        self.assertEqual(
            planner.candidate_group_counts(selected),
            {
                "four_inside_thumb_outside/left": 2,
                "four_inside_thumb_outside/right": 2,
                "thumb_inside_four_outside/left": 2,
                "thumb_inside_four_outside/right": 2,
            },
        )

    def test_default_candidate_search_covers_full_library(self):
        self.assertEqual(planner.parse_args([]).candidate_limit, 0)
        self.assertEqual(planner.parse_args(["--candidate-limit", "40"]).candidate_limit, 40)

    def test_quaternion_identity_and_axis_rotation(self):
        np.testing.assert_allclose(planner.quat_wxyz_to_matrix([1, 0, 0, 0]), np.eye(3))
        angle = math.pi / 2
        R = planner.quat_wxyz_to_matrix([math.cos(angle/2), 0, 0, math.sin(angle/2)])
        np.testing.assert_allclose(R @ [1, 0, 0], [0, 1, 0], atol=1e-8)

    def test_zyx_round_trip(self):
        pose = [.3, -.1, .8, .2, -.4, 1.1]
        rx, ry, rz = pose[3:]
        from scipy.spatial.transform import Rotation
        R = Rotation.from_euler('zyx', [rz, ry, rx]).as_matrix()
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, pose[:3]
        recovered = planner.pose_matrix_to_zyx(T)
        np.testing.assert_allclose(recovered, pose, atol=1e-8)

    def test_sdk_rotation_round_trip_random_and_singular_orientations(self):
        import warnings
        from scipy.spatial.transform import Rotation
        import goto_pose

        rotations = list(Rotation.random(100, random_state=42).as_matrix())
        rotations.extend(Rotation.from_euler("zyx", [.4, pitch, -.6]).as_matrix()
                         for pitch in (math.pi / 2, -math.pi / 2))
        for rotation in rotations:
            transform = np.eye(4)
            transform[:3, :3] = rotation
            transform[:3, 3] = [.3, -.2, -.4]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                fields = planner.pose_matrix_to_zyx(transform)
            recovered = goto_pose._zyx_matrix(*fields[3:])
            np.testing.assert_allclose(recovered, rotation, atol=1e-12)
            np.testing.assert_allclose(fields[:3], transform[:3, 3])

    def test_rotation_error_matches_sdk_so3_for_mixed_axis_poses(self):
        from scipy.spatial.transform import Rotation
        from types import SimpleNamespace
        import goto_pose

        first = [.7, -.4, 1.2]
        second = [-.5, .3, -.8]
        def pose(fields):
            return SimpleNamespace(x=0., y=0., z=0., rx=fields[0], ry=fields[1], rz=fields[2])
        expected = (Rotation.from_euler("zyx", first[::-1]).inv()
                    * Rotation.from_euler("zyx", second[::-1])).magnitude()
        _, actual = goto_pose._pose_errors(pose(first), pose(second))
        self.assertAlmostEqual(actual, expected, places=12)

    def test_projected_cad_bbox_covers_full_model_extent(self):
        vertices = np.array([[x, y, z] for x in (-.1, .1)
                             for y in (-.05, .05) for z in (-.02, .02)])
        T_base_object = np.eye(4)
        T_base_object[2, 3] = 1.0
        K = np.array([[100., 0., 50.], [0., 100., 40.], [0., 0., 1.]])
        bbox = planner.project_model_bbox(vertices, T_base_object, np.eye(4), K, (100, 100, 3))
        self.assertEqual(bbox, [39, 34, 22, 12])

    def test_library_pose_composition_and_outward(self):
        T_base_library = np.eye(4)
        T_base_library[:3, 3] = [1, 2, 3]
        candidate = {
            'candidate_id': 'test', 'mouth_id': 'right',
            'position_object_m': [.1, .2, .3],
            'quaternion_object_wxyz': [1, 0, 0, 0],
        }
        object_data = {'mouths': [{'id': 'right', 'outward_object': [1, 0, 0]}]}
        c, T, outward = next(planner.library_poses(T_base_library, {'candidates': [candidate]}, object_data))
        self.assertIs(c, candidate)
        np.testing.assert_allclose(T[:3, 3], [1.1, 2.2, 3.3])
        np.testing.assert_allclose(outward, [1, 0, 0])

    def test_palm_target_conversion_recovers_library_palm_for_both_sides(self):
        from scipy.spatial.transform import Rotation

        for side in ("left", "right"):
            T_base_palm = np.eye(4)
            T_base_palm[:3, :3] = Rotation.from_euler("zyx", [0.4, -0.3, 0.2]).as_matrix()
            T_base_palm[:3, 3] = [0.4, 0.1, 0.2]
            tcp_offset = np.array([0.01, -0.02, 0.03])
            T_base_sdk_tcp = planner.palm_to_sdk_tcp_pose(T_base_palm, side, tcp_offset)
            T_flange_tcp = np.eye(4)
            T_flange_tcp[:3, 3] = tcp_offset
            T_base_flange = T_base_sdk_tcp @ np.linalg.inv(T_flange_tcp)
            T_recovered_palm = T_base_flange @ planner.flange_to_palm_transform(side)
            np.testing.assert_allclose(T_recovered_palm, T_base_palm, atol=1e-12)

    def test_auto_pipe_points_prefers_nearer_well_supported_plane(self):
        h, w = 120, 160
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        depth = np.full((h, w), 1.5, dtype=np.float32)

        # Two conveyor planes are visible. The lower plane is nearer to the
        # camera and carries a pale object protruding 8 cm above it.
        rgb[:60] = (20, 110, 55)
        rgb[60:] = (20, 110, 55)
        depth[60:] = .7
        rgb[75:105, 60:100] = (220, 220, 220)
        depth[75:105, 60:100] = .62

        K = np.array([[150., 0., 80.], [0., 150., 60.], [0., 0., 1.]])
        points, evidence = planner.auto_pipe_points(
            rgb, depth, K, np.eye(4), belt_roi_px=(0, 0, w, h))

        self.assertAlmostEqual(evidence["plane_median_depth_m"], .7, places=3)
        self.assertEqual(evidence["plane_selection"],
                         "nearest sufficiently supported plane in belt ROI")
        self.assertEqual(evidence["component_bbox_xywh"], [60, 75, 40, 30])
        self.assertGreater(len(points), 80)


if __name__ == '__main__':
    unittest.main()
