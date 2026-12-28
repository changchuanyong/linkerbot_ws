"""Motion safety regression tests. All hardware, IK, GUI and detection are mocked."""
import contextlib
import io
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calibration import calibrate_eye_to_hand as calibration


def pose(values=(0, 0, 0, 0, 0, 0)):
    return SimpleNamespace(**dict(zip(('x', 'y', 'z', 'rx', 'ry', 'rz'), values)))


def arguments(*extra):
    return calibration.parse_args([
        '--serial', 'test', '--initial-pose', '0', '0', '0', '0', '0', '0',
        '--initial-pose-only', *extra,
    ])


def arm_mock():
    arm = Mock()
    arm.get_angles.return_value = [0.] * 7
    arm.get_pose.return_value = pose()
    arm.get_joint_limits.return_value = [(-2., 2.)] * 7
    return arm


GOOD_IK = (0.1, [0.1] * 7, 0.00001, 0.00001, 0)


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.arm = arm_mock()
        self.args = arguments()
        self.output = contextlib.redirect_stdout(io.StringIO())
        self.output.__enter__()
        self.addCleanup(self.output.__exit__, None, None, None)

    def test_slow_defaults_and_invalid_arguments(self):
        self.assertEqual(self.args.velocity, 0.10)
        self.assertEqual(self.args.acceleration, 1.0)
        self.assertEqual(self.args.max_joint_delta, 0.30)
        invalid = [
            ['--initial-pose-only'],
            ['--preview-only', '--initial-pose', *['0'] * 6],
            ['--preview-only', '--check-only'],
            ['--initial-pose', *['0'] * 5, 'nan', '--initial-pose-only'],
            ['--tag-size', 'nan'], ['--tag-size', 'inf'],
            ['--tag-size', '.04', '--velocity', 'nan'],
            ['--tag-size', '.04', '--velocity', '0'],
            ['--tag-size', '.04', '--velocity', '51'],
            ['--tag-size', '.04', '--acceleration', '.5'],
            ['--tag-size', '.04', '--acceleration', '51'],
            ['--tag-size', '.04', '--tcp', '0', '0', 'inf'],
            ['--tag-size', '.04', '--initial-step-max-joint-delta', '.31'],
            ['--initial-pose', *['0'] * 6, '--initial-pose-only', '--no-preview'],
        ]
        for extra in invalid:
            with self.subTest(extra=extra), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    calibration.parse_args(['--serial', 'test', *extra])

    def test_plan_is_read_only(self):
        with patch.object(calibration.goto, '_settle', return_value=True), \
                patch.object(calibration.goto, '_solve_ik', return_value=GOOD_IK):
            self.assertEqual(calibration.plan_initial_pose(self.arm, pose(), self.args), [.1] * 7)
        self.arm.enable.assert_not_called()
        self.arm.move_j.assert_not_called()
        self.arm.move_p.assert_not_called()

    def test_bad_plans_never_enable_or_move(self):
        bad_plans = [None,
                     (.1, [float('nan')] * 7, 0., 0., 0),
                     (.1, [.1] * 6, 0., 0., 0),
                     (.1, [.1] * 7, .01, 0., 0)]
        for result in bad_plans:
            with self.subTest(result=result), \
                    patch.object(calibration.goto, '_settle', return_value=True), \
                    patch.object(calibration.goto, '_solve_ik', return_value=result):
                with self.assertRaises(RuntimeError):
                    calibration.plan_initial_pose(self.arm, pose(), self.args)
        self.arm.enable.assert_not_called()
        self.arm.move_j.assert_not_called()

    def test_large_initial_delta_is_accepted_and_staged(self):
        target_joints = [1.284] + [0.] * 6
        result = (1.284, target_joints, 0., 0., 0)
        with patch.object(calibration.goto, '_settle', return_value=True), \
                patch.object(calibration.goto, '_solve_ik', return_value=result):
            solution = calibration.plan_initial_pose(self.arm, pose(), self.args)
        self.assertEqual(solution, target_joints)  # no total 0.30-rad rejection

        state = [0.] * 7
        self.arm.get_angles.side_effect = lambda: list(state)
        def simulated_move(q, blocking=True):
            state[:] = q
        self.arm.move_j.side_effect = simulated_move
        with patch.object(calibration.goto, '_settle', return_value=True):
            calibration.move_initial_pose_staged(self.arm, pose(), solution, self.args)
        expected_segments = 7  # ceil(1.284 / 0.20)
        self.assertEqual(self.arm.move_j.call_count, expected_segments)
        previous = [0.] * 7
        for call in self.arm.move_j.call_args_list:
            waypoint = call.args[0]
            self.assertLessEqual(max(abs(q - a) for q, a in zip(waypoint, previous)), .20 + 1e-9)
            self.assertTrue(call.kwargs['blocking'])
            previous = waypoint
        self.arm.emergency_stop.assert_not_called()

    def test_staged_initial_motion_accepts_small_final_joint_residual(self):
        state = [0.] * 7
        target_joints = [1.309] + [0.] * 6
        self.arm.get_angles.side_effect = lambda: list(state)
        moves = 0
        def simulated_move(q, blocking=True):
            nonlocal moves
            moves += 1
            state[:] = q
            if moves == 7:
                state[0] -= 0.002  # realistic residual after the final planned segment
        self.arm.move_j.side_effect = simulated_move
        with patch.object(calibration.goto, '_settle', return_value=True):
            calibration.move_initial_pose_staged(
                self.arm, pose(), target_joints, self.args
            )
        self.assertEqual(self.arm.move_j.call_count, 7)
        self.assertLessEqual(abs(target_joints[0] - state[0]),
                             calibration.INITIAL_JOINT_CONVERGENCE_TOL)
        self.arm.emergency_stop.assert_not_called()

    def test_staged_initial_motion_stops_if_segment_fails(self):
        self.arm.move_j.side_effect = RuntimeError('motor fault')
        with self.assertRaises(RuntimeError):
            calibration.move_initial_pose_staged(
                self.arm, pose(), [1.284] + [0.] * 6, self.args
            )
        self.arm.move_j.assert_called_once()
        self.arm.emergency_stop.assert_called_once()

    def test_plan_rejects_unsettled_or_bad_feedback(self):
        with patch.object(calibration.goto, '_settle', return_value=False), \
                patch.object(calibration.goto, '_solve_ik') as solve:
            with self.assertRaises(RuntimeError):
                calibration.plan_initial_pose(self.arm, pose(), self.args)
            solve.assert_not_called()
        self.arm.get_angles.return_value = [float('nan')] * 7
        with patch.object(calibration.goto, '_settle', return_value=True), \
                patch.object(calibration.goto, '_solve_ik') as solve:
            with self.assertRaises(RuntimeError):
                calibration.plan_initial_pose(self.arm, pose(), self.args)
            solve.assert_not_called()

    def test_executes_exact_checked_joints_without_second_ik(self):
        with patch.object(calibration.goto, '_settle', return_value=True):
            actual = calibration.move_checked_joints(self.arm, pose(), [.1] * 7, self.args, 'test')
        self.assertIs(actual, self.arm.get_pose.return_value)
        self.arm.move_j.assert_called_once_with([.1] * 7, blocking=True)
        self.arm.move_p.assert_not_called()
        self.arm.inverse_kinematics.assert_not_called()
        self.arm.emergency_stop.assert_not_called()

    def test_runtime_delta_rechecked_before_move(self):
        self.arm.get_angles.return_value = [-.3] * 7
        with self.assertRaises(RuntimeError):
            calibration.move_checked_joints(self.arm, pose(), [.1] * 7, self.args, 'test')
        self.arm.move_j.assert_not_called()
        self.arm.emergency_stop.assert_called_once()

    def test_move_error_or_interrupt_stops(self):
        for error in (RuntimeError('motor'), KeyboardInterrupt()):
            with self.subTest(error=error):
                self.arm.reset_mock()
                self.arm.move_j.side_effect = error
                with self.assertRaises(type(error)):
                    calibration.move_checked_joints(self.arm, pose(), [.1] * 7, self.args, 'test')
                self.arm.emergency_stop.assert_called_once()

    def test_failure_to_settle_stops(self):
        with patch.object(calibration.goto, '_settle', return_value=False):
            with self.assertRaises(RuntimeError):
                calibration.move_checked_joints(self.arm, pose(), [.1] * 7, self.args, 'test')
        self.arm.emergency_stop.assert_called_once()

    def test_arrival_error_or_nonfinite_stops(self):
        for x in (.1, float('nan')):
            self.arm.reset_mock()
            self.arm.get_pose.return_value = pose((x, 0, 0, 0, 0, 0))
            with patch.object(calibration.goto, '_settle', return_value=True):
                with self.assertRaises(RuntimeError):
                    calibration.move_checked_joints(self.arm, pose(), [.1] * 7, self.args, 'test')
            self.arm.emergency_stop.assert_called_once()


class RunMotionTests(unittest.TestCase):
    def setUp(self):
        self.arm = arm_mock()
        self.simulated_joints = [0.] * 7
        self.arm.get_angles.side_effect = lambda: list(self.simulated_joints)
        def simulate_joint_motion(q, blocking=True):
            self.simulated_joints[:] = q
        self.arm.move_j.side_effect = simulate_joint_motion
        self.camera = Mock()
        self.camera.next_frame.return_value = (
            np.zeros((120, 320, 3), dtype=np.uint8),
            np.ones((120, 320), dtype=np.float32), None, None, {},
        )
        self.sdk = SimpleNamespace(A7=Mock(return_value=self.arm),
                                   Pose=SimpleNamespace(from_list=pose))
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        def enter(p):
            return self.stack.enter_context(p)
        enter(contextlib.redirect_stdout(io.StringIO()))
        enter(patch('workspace_sdk.use_sdk'))
        enter(patch.dict(sys.modules, {'linkerbot_arm': self.sdk}))
        # resolve_arm probes real CAN interfaces via the SDK; keep it offline.
        enter(patch('can_identity.resolve_arm', side_effect=lambda name, side: name))
        self.camera_factory = enter(patch.object(calibration, 'OrbbecCamera', return_value=self.camera))
        self.detector = enter(patch.object(calibration, 'make_apriltag_detector'))
        self.capture = enter(patch.object(calibration, 'capture_tag_pose'))
        enter(patch.object(calibration.goto, '_settle', return_value=True))
        self.solve = enter(patch.object(calibration.goto, '_solve_ik', return_value=GOOD_IK))
        self.confirm = enter(patch('builtins.input', return_value='MOVE'))
        enter(patch.object(cv2, 'imshow'))
        self.wait_keys = enter(patch.object(cv2, 'waitKey', return_value=ord('q')))
        enter(patch.object(cv2, 'destroyAllWindows'))

    def test_initial_check_only_has_no_camera_no_enable_no_motion(self):
        for only in (True, False):
            with self.subTest(initial_pose_only=only):
                args = arguments('--check-only')
                args.initial_pose_only = only
                args.tag_size = .04
                self.assertEqual(calibration.run(args), 0)
        self.camera_factory.assert_not_called()
        self.confirm.assert_not_called()
        self.detector.assert_not_called()
        self.capture.assert_not_called()
        self.arm.enable.assert_not_called()
        self.arm.disable.assert_not_called()
        self.arm.move_j.assert_not_called()
        self.arm.move_p.assert_not_called()

    def test_cancel_before_preposition_does_not_enable(self):
        self.confirm.return_value = 'no'
        self.assertEqual(calibration.run(arguments()), 0)
        self.arm.enable.assert_not_called()
        self.arm.move_j.assert_not_called()
        self.camera.close.assert_called_once()
        self.arm.close.assert_called_once()

    def test_preposition_only_uses_limits_then_previews_and_cleans_up(self):
        # Record order across enable, limits, movement and camera read.
        events = Mock()
        for name in ('enable', 'set_velocities', 'set_accelerations', 'move_j', 'disable'):
            events.attach_mock(getattr(self.arm, name), name)
        events.attach_mock(self.camera.next_frame, 'frame')
        self.assertEqual(calibration.run(arguments()), 0)
        self.assertEqual(self.solve.call_count, 2)  # second solve after operator wait/enable
        self.arm.set_velocities.assert_called_once_with([.10] * 7)
        self.arm.set_accelerations.assert_called_once_with([1.] * 7)
        self.arm.move_j.assert_called_once_with([.1] * 7, blocking=True)
        self.assertEqual([call[0] for call in events.mock_calls],
                         ['enable', 'set_velocities', 'set_accelerations', 'move_j', 'frame', 'disable'])
        self.detector.assert_not_called()
        self.capture.assert_not_called()
        self.arm.disable.assert_called_once()
        self.arm.close.assert_called_once()
        self.camera.close.assert_called_once()  # borrowed preview camera not double-closed

    def test_large_initial_move_is_segmented_not_rejected_by_total_delta(self):
        self.solve.side_effect = [GOOD_IK, (.5, [.5] * 7, 0., 0., 0)]
        state = [0.] * 7
        self.arm.get_angles.side_effect = lambda: list(state)
        def simulated_move(q, blocking=True):
            state[:] = q
        self.arm.move_j.side_effect = simulated_move
        self.assertEqual(calibration.run(arguments()), 0)
        self.assertEqual(self.arm.move_j.call_count, 3)  # ceil(.5 / .2)
        previous = [0.] * 7
        for call in self.arm.move_j.call_args_list:
            waypoint = call.args[0]
            self.assertLessEqual(max(abs(q - a) for q, a in zip(waypoint, previous)), .20 + 1e-9)
            previous = waypoint

    def test_enable_or_limit_failure_cleans_up(self):
        for method in ('enable', 'set_velocities', 'set_accelerations'):
            with self.subTest(method=method):
                self.arm.reset_mock()
                self.camera.reset_mock()
                mock = getattr(self.arm, method)
                mock.side_effect = RuntimeError(method)
                with self.assertRaises(RuntimeError):
                    calibration.run(arguments())
                self.arm.move_j.assert_not_called()
                self.arm.emergency_stop.assert_called()
                self.arm.disable.assert_called_once()
                self.arm.close.assert_called_once()
                self.camera.close.assert_called_once()
                mock.side_effect = None

    def test_preview_error_stops_and_cleans_up(self):
        self.camera.next_frame.side_effect = TimeoutError('no frames')
        with self.assertRaises(TimeoutError):
            calibration.run(arguments())
        self.arm.emergency_stop.assert_called()
        self.arm.disable.assert_called_once()
        self.camera.close.assert_called_once()

    def test_no_tag_keeps_arm_enabled_until_operator_confirms_disable(self):
        args = arguments()
        args.initial_pose_only = False
        args.tag_size = .04
        self.capture.return_value = (None, None)
        self.confirm.side_effect = ['MOVE', 'DISABLE']
        self.assertEqual(calibration.run(args), 2)
        self.arm.move_j.assert_called_once()  # initial positioning only; no sampling motion
        self.arm.emergency_stop.assert_called_once()  # latch current encoder positions
        self.arm.disable.assert_called_once()  # only after explicit DISABLE confirmation
        self.arm.close.assert_called_once()
        self.camera.close.assert_called_once()

    def test_tag_retry_from_hold_does_not_move_arm(self):
        args = arguments()
        args.initial_pose_only = False
        args.tag_size = .04
        detected = ({
            'T_camera_tag': np.eye(4), 'reprojection_error_px_median': 0.,
            'frames_used': 5, 'camera_metadata': {}, 'rgb': None,
        }, 0)
        self.capture.side_effect = [(None, None), detected]
        self.wait_keys.side_effect = [ord('r')]
        # The one MOVE confirmation authorizes the complete run. After the
        # operator retries Tag detection, no second confirmation is requested.
        self.confirm.return_value = 'MOVE'
        args.min_samples = 10
        with patch.object(calibration, 'generate_waypoints', return_value=[]):
            with self.assertRaisesRegex(RuntimeError, '少于 min-samples'):
                calibration.run(args)
        self.assertEqual(self.confirm.call_count, 1)
        self.assertEqual(self.capture.call_count, 2)
        self.arm.move_j.assert_called_once()  # no extra movement while waiting/retrying
        self.arm.disable.assert_called_once()  # cancellation follows ordinary cleanup

    def test_full_calibration_uses_preposition_then_checked_sampling(self):
        args = arguments()
        args.initial_pose_only = False
        args.tag_size = .04
        self.capture.return_value = ({
            'T_camera_tag': np.eye(4), 'reprojection_error_px_median': 0.,
            'frames_used': 5, 'camera_metadata': {}, 'rgb': None,
        }, 0)
        with patch.object(calibration, 'generate_waypoints', return_value=[('a', pose())] * 10), \
                patch.object(calibration, 'check_rotation_excitation', return_value=(np.ones(3), 20.)), \
                patch.object(calibration, 'solve_eye_to_hand', return_value=(
                    np.eye(4), np.eye(4), 'mock',
                    {'translation_rms_m': 0., 'rotation_rms_rad': 0.}, {})), \
                patch.object(calibration, 'write_outputs') as write:
            self.assertEqual(calibration.run(args), 0)
            write.assert_called_once()
        self.assertEqual(self.confirm.call_count, 1)
        self.arm.enable.assert_called_once()  # keep holding between positioning and sampling
        self.assertEqual(self.arm.move_j.call_count, 11)
        self.arm.move_p.assert_not_called()
        self.arm.disable.assert_called_once()
        self.camera.close.assert_called_once()

    def test_preposition_confirmation_is_reused_for_sampling(self):
        args = arguments()
        args.initial_pose_only = False
        args.tag_size = .04
        self.confirm.return_value = 'MOVE'
        self.capture.return_value = ({
            'T_camera_tag': np.eye(4), 'reprojection_error_px_median': 0.,
            'frames_used': 5, 'camera_metadata': {}, 'rgb': None,
        }, 0)
        with patch.object(calibration, 'generate_waypoints', return_value=[('a', pose())] * 10), \
                patch.object(calibration, 'check_rotation_excitation', return_value=(np.ones(3), 20.)), \
                patch.object(calibration, 'solve_eye_to_hand', return_value=(
                    np.eye(4), np.eye(4), 'mock',
                    {'translation_rms_m': 0., 'rotation_rms_rad': 0.}, {})), \
                patch.object(calibration, 'write_outputs'):
            self.assertEqual(calibration.run(args), 0)
        self.assertEqual(self.confirm.call_count, 1)
        self.assertEqual(self.arm.move_j.call_count, 11)  # preposition + 10 sampling waypoints
        self.arm.disable.assert_called_once()

    def test_motion_interrupt_stops_and_disables(self):
        self.arm.move_j.side_effect = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            calibration.run(arguments())
        self.arm.emergency_stop.assert_called()
        self.arm.disable.assert_called_once()
        self.arm.close.assert_called_once()
        self.camera.close.assert_called_once()

    def test_normal_check_only_never_moves(self):
        args = calibration.parse_args(['--serial', 'test', '--tag-size', '.04', '--check-only'])
        self.capture.return_value = ({
            'T_camera_tag': np.eye(4), 'reprojection_error_px_median': 0.,
            'frames_used': 5, 'camera_metadata': {}, 'rgb': None,
        }, 0)
        with patch.object(calibration, 'generate_waypoints', return_value=[('a', pose())] * 10):
            self.assertEqual(calibration.run(args), 0)
        self.arm.enable.assert_not_called()
        self.arm.move_j.assert_not_called()
        self.confirm.assert_not_called()


class CalibrationResidualTests(unittest.TestCase):
    def test_rotation_span_checks_both_sides_of_initial_pose(self):
        angle = np.deg2rad(8.)
        samples = [
            {"T_base_ee": calibration.pose_to_matrix(pose((0, 0, 0, rx, ry, 0)))}
            for rx, ry in ((0., 0.), (angle, 0.), (-angle, 0.), (0., angle), (0., -angle))
        ]
        excitation, span = calibration.check_rotation_excitation(samples)
        self.assertAlmostEqual(span, 16.)
        self.assertGreaterEqual(excitation[1], angle)
        one_axis_excitation, one_axis_span = calibration.check_rotation_excitation(samples[:3])
        self.assertAlmostEqual(one_axis_span, 16.)
        self.assertAlmostEqual(one_axis_excitation[1], 0.)

    def test_per_sample_closure_diagnostics_are_returned(self):
        identity = np.eye(4)
        moved = np.eye(4)
        moved[0, 3] = 0.01
        samples = [
            {"label": "initial", "T_base_ee": identity,
             "T_camera_tag": identity, "reprojection_error_px_median": 0.2},
            {"label": "x+", "T_base_ee": moved,
             "T_camera_tag": identity, "reprojection_error_px_median": 0.3},
        ]
        metrics = calibration.calibration_residuals(samples, identity, identity)
        self.assertEqual([x["label"] for x in metrics["per_sample"]], ["initial", "x+"])
        self.assertAlmostEqual(metrics["per_sample"][0]["translation_error_m"], 0.0)
        self.assertAlmostEqual(metrics["per_sample"][1]["translation_error_m"], 0.01)
        self.assertAlmostEqual(metrics["per_sample"][1]["reprojection_error_px_median"], 0.3)


if __name__ == '__main__':
    unittest.main()
