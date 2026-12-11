"""Unit tests for the read-only pipe grasp planner geometry helpers."""
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plan_pipe_grasp as planner


class PlannerGeometryTests(unittest.TestCase):
    def test_quaternion_identity_and_axis_rotation(self):
        np.testing.assert_allclose(planner.quat_wxyz_to_matrix([1, 0, 0, 0]), np.eye(3))
        angle = math.pi / 2
        R = planner.quat_wxyz_to_matrix([math.cos(angle/2), 0, 0, math.sin(angle/2)])
        np.testing.assert_allclose(R @ [1, 0, 0], [0, 1, 0], atol=1e-8)

    def test_zyx_round_trip(self):
        pose = [.3, -.1, .8, .2, -.4, 1.1]
        rx, ry, rz = pose[3:]
        from scipy.spatial.transform import Rotation
        R = Rotation.from_euler('ZYX', [rz, ry, rx]).as_matrix()
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, pose[:3]
        recovered = planner.pose_matrix_to_zyx(T)
        np.testing.assert_allclose(recovered, pose, atol=1e-8)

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


if __name__ == '__main__':
    unittest.main()
