import math
import unittest

from pipe_sorting.geometry import (
    candidate_tcp_transform,
    pose_to_transform,
    quaternion_to_zyx_euler,
    sdk_euler_to_rotation,
    transform_to_pose,
    validate_transform,
)
from pipe_sorting.ik_check import check_ik


IDENTITY = (1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0)


class GeometryTests(unittest.TestCase):
    def test_identity_chain_preserves_pose(self):
        pose = pose_to_transform((0.3, -0.2, 0.8), (0.0, 0.0, 0.0, 2.0))
        result = candidate_tcp_transform(validate_transform(IDENTITY), pose, validate_transform(IDENTITY))
        position, quaternion = transform_to_pose(result)
        self.assertEqual(position, (0.3, -0.2, 0.8))
        self.assertAlmostEqual(quaternion[3], 1.0)

    def test_transform_composition_rotates_translation(self):
        half = math.sqrt(0.5)
        base_from_camera = pose_to_transform((1.0, 0.0, 0.0), (0.0, 0.0, half, half))
        camera_from_target = pose_to_transform((1.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
        target_from_tcp = pose_to_transform((0.0, 0.2, 0.0), (0.0, 0.0, 0.0, 1.0))
        result = candidate_tcp_transform(base_from_camera, camera_from_target, target_from_tcp)
        position, _ = transform_to_pose(result)
        self.assertAlmostEqual(position[0], 0.8, places=8)
        self.assertAlmostEqual(position[1], 1.0, places=8)

    def test_bad_transform_rejected(self):
        with self.assertRaises(ValueError):
            validate_transform([0.0] * 16)
        with self.assertRaises(ValueError):
            validate_transform(IDENTITY[:-1] + (0.0,))

    def test_quaternion_to_sdk_euler_round_trip(self):
        # Include all three axes: pure yaw would not expose an Euler convention
        # mismatch between common RPY and the SDK's lowercase zyx sequence.
        roll_x, pitch_y, yaw_z = 0.31, -0.27, 0.63
        rotation = sdk_euler_to_rotation(roll_x, pitch_y, yaw_z)
        _, quaternion = transform_to_pose(tuple(
            tuple(rotation[row][col] if col < 3 else 0.0 for col in range(4))
            for row in range(3)
        ) + ((0.0, 0.0, 0.0, 1.0),))
        sdk_fields = quaternion_to_zyx_euler(quaternion)
        reconstructed = sdk_euler_to_rotation(*sdk_fields)
        for row in range(3):
            for col in range(3):
                self.assertAlmostEqual(reconstructed[row][col], rotation[row][col], places=8)


class FakePose:
    def __init__(self, values):
        self._values = values

    def to_list(self):
        return self._values


class FakeArm:
    def get_angles(self):
        return [0.0] * 7

    def get_joint_limits(self):
        return [(-2.0, 2.0)] * 7

    def inverse_kinematics(self, target, current_angles):
        return list(current_angles)

    def forward_kinematics(self, joints):
        return FakePose([0.0] * 6)

    def enable(self):
        raise AssertionError("IK check must never enable the arm")

    def move_p(self, *_args, **_kwargs):
        raise AssertionError("IK check must never move the arm")


class IKTests(unittest.TestCase):
    def test_check_only_reports_reachable(self):
        result = check_ik(FakeArm(), [0.0] * 6)
        self.assertTrue(result.reachable)
        self.assertEqual(result.reason, "ik_ok_motion_disabled")

    def test_large_joint_change_is_rejected(self):
        class FarArm(FakeArm):
            def inverse_kinematics(self, target, current_angles):
                return [1.0] * 7

            def forward_kinematics(self, joints):
                return FakePose([0.0] * 6)

        result = check_ik(FarArm(), [0.0] * 6, max_joint_delta_rad=0.5)
        self.assertFalse(result.reachable)
        self.assertEqual(result.reason, "joint_delta_over_limit")

    def test_joint_solution_outside_limits_is_rejected(self):
        class OutOfLimitsArm(FakeArm):
            def inverse_kinematics(self, target, current_angles):
                return [3.0] * 7

        result = check_ik(OutOfLimitsArm(), [0.0] * 6)
        self.assertFalse(result.reachable)
        self.assertEqual(result.reason, "ik_failed_or_fk_validation_failed")

    def test_malformed_joint_limits_are_rejected(self):
        class InvalidLimitsArm(FakeArm):
            def get_joint_limits(self):
                return [(-2.0, 2.0)] * 6 + [(1.0, 1.0)]

        result = check_ik(InvalidLimitsArm(), [0.0] * 6)
        self.assertFalse(result.reachable)
        self.assertEqual(result.reason, "invalid_joint_feedback_or_limits")


if __name__ == "__main__":
    unittest.main()
