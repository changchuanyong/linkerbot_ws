import unittest
from unittest.mock import Mock

from pipe_sorting.grasp_cycle import CycleFailed, run_cycle


class GraspCycleTests(unittest.TestCase):
    def setUp(self):
        self.backend = Mock()
        self.observer = Mock()
        self.backend.verify_lift.return_value = {"contact": True}
        self.observer.verify_lift.return_value = {"observed_lift_m": 0.055}
        self.observer.verify_return.return_value = {"height_error_m": 0.001}

    def test_verified_cycle_includes_object_evidence_and_finish(self):
        result = run_cycle(self.backend, self.observer)
        self.assertEqual(result["outcome"], "verified")
        self.assertEqual(result["completed"][-4:], [
            "verify_object_lift", "lower_to_fixture", "verify_object_return", "finish",
        ])
        self.assertEqual(result["evidence"]["verify_object_lift"], {"observed_lift_m": 0.055})
        self.backend.abort.assert_not_called()

    def test_failed_preclosure_observation_inhibits_closure_and_lift(self):
        self.observer.check_target.side_effect = [None, None, RuntimeError("pipe moved")]
        with self.assertRaises(CycleFailed) as exc:
            run_cycle(self.backend, self.observer)
        self.assertEqual(exc.exception.report["failed_stage"], "confirm_closure_target")
        self.backend.close_hand.assert_not_called()
        self.backend.lift.assert_not_called()
        self.backend.abort.assert_called_once_with()

    def test_failed_target_refresh_inhibits_descent_and_closure(self):
        self.backend.supports_target_correction = True
        self.backend.correct_target = Mock()
        self.observer.refresh_target.side_effect = RuntimeError("vision stale")
        with self.assertRaises(CycleFailed) as exc:
            run_cycle(self.backend, self.observer)
        self.assertEqual(exc.exception.report["failed_stage"], "correct_descent_target")
        self.backend.correct_target.assert_not_called()
        self.backend.descend.assert_not_called()
        self.backend.close_hand.assert_not_called()

    def test_fresh_target_is_applied_before_descent(self):
        self.backend.supports_target_correction = True
        self.backend.correct_target = Mock(return_value={"target_sdk_pose": [0.1] * 6})
        self.observer.refresh_target.return_value = {"target_sdk_pose": [0.1] * 6}
        result = run_cycle(self.backend, self.observer)
        self.backend.correct_target.assert_called_once_with([0.1] * 6)
        self.assertLess(result["completed"].index("correct_descent_target"),
                        result["completed"].index("descend"))
        self.assertEqual(result["evidence"]["correct_descent_target"],
                         {"target_sdk_pose": [0.1] * 6})

    def test_arm_and_hand_evidence_alone_cannot_pass_a_physical_pick(self):
        self.observer.verify_lift.side_effect = TimeoutError("target occluded")
        with self.assertRaises(CycleFailed) as exc:
            run_cycle(self.backend, self.observer)
        self.assertEqual(exc.exception.report["failed_stage"], "verify_object_lift")
        self.backend.finish.assert_not_called()
        self.backend.abort.assert_called_once_with()

    def test_interrupt_and_stop_failure_preserved(self):
        self.backend.lift.side_effect = KeyboardInterrupt()
        self.backend.abort.side_effect = RuntimeError("CAN offline")
        with self.assertRaises(CycleFailed) as exc:
            run_cycle(self.backend, self.observer)
        self.assertIn("KeyboardInterrupt", exc.exception.report["error"])
        self.assertIn("CAN offline", exc.exception.report["abort_error"])
        self.backend.finish.assert_not_called()

    def test_failed_return_verification_inhibits_release(self):
        self.observer.verify_return.side_effect = RuntimeError("pipe above support")
        with self.assertRaises(CycleFailed) as exc:
            run_cycle(self.backend, self.observer)
        self.assertEqual(exc.exception.report["failed_stage"], "verify_object_return")
        self.backend.finish.assert_not_called()

    def test_physical_cycle_requires_observer_before_first_action(self):
        self.backend.requires_object_observation = True
        with self.assertRaises(ValueError):
            run_cycle(self.backend)
        self.backend.prepare.assert_not_called()
