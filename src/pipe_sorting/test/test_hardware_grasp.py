"""Exercise the physical backend with in-process A7 and O6 stand-ins."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace as Record
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

from linkerbot_log import session
from linkerbot_log.reader import read_tlog

from pipe_sorting.hardware_grasp import HardwareBackend


OPEN = (90, 40, 90, 90, 90, 90)
CLOSED = (25, 40, 25, 25, 25, 25)
CONFIG = {
    "arm_side": "right", "hand_side": "right",
    "arm_can": "fake-arm", "hand_can": "fake-hand", "hand_serial": "fake",
    "tcp_offset_m": [0, 0, 0], "workspace_min_m": [-1, -1, 0],
    "workspace_max_m": [1, 1, 1], "pregrasp_offset_m": [0, 0, .02],
    "lift_height_m": .04, "hand_open_percent": OPEN, "hand_close_percent": CLOSED,
    "hand_current_limits_raw": [40] * 6, "contact_gap_percent": 4,
    "contact_current_rise_raw": 5, "stage_timeout_s": 1.,
}
TARGET = (.1, .1, .4, 0., 0., 0.)


class Clock:
    def __init__(self):
        self.t = 1.

    def monotonic(self):
        return self.t

    def sleep(self, duration):
        self.t += duration


class Arm:
    def __init__(self, clock):
        self.clock = clock
        self.angles = [.1, .1, .42, 0., 0., 0., 0.]
        self.moves = []
        self.connected = True
        self.is_moving = Mock(return_value=False)
        self.wait_motion_done = Mock()
        self.set_velocities = Mock()
        self.set_accelerations = Mock()
        self.emergency_stop = Mock()

    def get_feedback(self):
        return Record(joints=[Record(angle=q, velocity=0.) for q in self.angles],
                      is_fresh=lambda age: self.connected,
                      oldest_received_at=self.clock.monotonic())

    def move_j(self, joints, *, blocking):
        assert not blocking
        self.moves.append(tuple(joints))
        self.angles = list(joints)

    def get_joint_limits(self):
        return [(-2., 2.)] * 7

    def forward_kinematics(self, joints):
        return Record(to_list=lambda: joints[:6])

    def inverse_kinematics(self, pose, *, current_angles):
        return [*pose, current_angles[-1]]


def sample(values, field="raw", origin="device_response"):
    meta = Record(valid=True, within_declared_range=True, stale=False,
                  age_s=0., origin=Record(value=origin))
    return Record(meta=meta, **{field: tuple(values)})


def delivery(stage):
    return Record(stage=Record(value=stage), wait=lambda timeout: Record(value=stage))


class Hand:
    def __init__(self):
        self.angles = OPEN
        self.cmds = []
        self.current_limits = ()
        self.limit_stage = "acknowledged"
        self.limit_origin = "device_config_response"
        self.graspable = True
        self.holding = False

    def set_percent_angles(self, angles):
        self.cmds.append(tuple(angles))
        self.holding = self.graspable and tuple(angles) == CLOSED
        self.angles = tuple(40 if self.holding and i in (0, 2) else x
                            for i, x in enumerate(angles))
        return delivery("dispatched")

    def get_angles(self, *, timeout):
        return sample(self.angles, "percent")

    def get_currents(self, *, timeout):
        return sample([18 if self.holding and i in (0, 2) else 2 for i in range(6)])

    def get_faults(self, *, timeout):
        return sample([0] * 6)

    def set_current_limits(self, limits):
        self.current_limits = tuple(limits)
        return delivery(self.limit_stage)

    def get_current_limits(self, *, timeout):
        return sample(self.current_limits, origin=self.limit_origin)


@unittest.skipUnless(find_spec("scipy"), "The A7 planning environment requires SciPy")
class HardwareGraspTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.arm = Arm(self.clock)
        self.hand = Hand()
        self.addCleanup(patch.stopall)
        patch("pipe_sorting.hardware_grasp.time", self.clock).start()

    def start(self, execute=True):
        backend = HardwareBackend(CONFIG, TARGET, execute=execute)
        self.backend = backend
        # All device construction and I/O are substituted, including the
        # A7-only status register read used for the enable interlock.
        backend.arm, backend.hand = self.arm, self.hand
        backend._check_enabled = Mock()
        backend._pose_factory = list
        backend.prepare()
        return backend

    def at_target(self):
        backend = self.start()
        backend.open_hand()
        backend.approach()
        backend.descend()
        return backend

    def test_successful_physical_sequence_on_mock_devices(self):
        backend = self.at_target()
        backend.close_hand()
        backend.lift()
        metrics = backend.verify_lift()
        self.assertAlmostEqual(metrics["tcp_rise_m"], CONFIG["lift_height_m"])
        self.assertEqual(metrics["contact_channels"], [0, 2])
        with self.assertRaises(RuntimeError):
            backend.finish()
        backend.lower_to_fixture()
        self.assertTrue(self.hand.holding)
        self.assertAlmostEqual(self.arm.angles[2], TARGET[2])
        backend.finish()
        self.assertEqual(self.hand.cmds, [OPEN, CLOSED, OPEN])
        self.assertAlmostEqual(self.arm.angles[2], TARGET[2] + CONFIG["pregrasp_offset_m"][2])
        self.arm.set_velocities.assert_called_once_with([.15] * 7)
        self.arm.set_accelerations.assert_called_once_with([1.] * 7)

    def test_preflight_never_writes_to_either_device(self):
        backend = self.start(execute=False)
        self.assertTrue(all(backend.routes.values()))
        with self.assertRaises(RuntimeError):
            backend.open_hand()
        self.assertFalse(self.hand.cmds or self.hand.current_limits or self.arm.moves)
        self.arm.set_velocities.assert_not_called()
        self.arm.emergency_stop.assert_not_called()

    def test_stationary_target_correction_replans_from_measured_pregrasp(self):
        backend = self.start()
        backend.open_hand()
        backend.approach()
        corrected = (TARGET[0] + .002, TARGET[1], TARGET[2], *TARGET[3:])
        report = backend.correct_target(corrected)
        self.assertEqual(backend.target, corrected)
        self.assertAlmostEqual(backend.pregrasp[0], corrected[0])
        self.assertTrue(all(backend.routes.values()))
        self.assertEqual(report["target_sdk_pose"], list(corrected))
        backend.descend()
        self.assertEqual(backend._stage, "at_target")

    def test_invalid_stationary_correction_leaves_original_plan_intact(self):
        backend = self.start()
        backend.open_hand()
        backend.approach()
        original_target, original_routes = backend.target, backend.routes
        with self.assertRaisesRegex(ValueError, "outside calibrated workspace"):
            backend.correct_target((2., TARGET[1], TARGET[2], *TARGET[3:]))
        self.assertEqual(backend.target, original_target)
        self.assertIs(backend.routes, original_routes)
        self.assertEqual(backend._stage, "approached")

    def test_side_must_be_explicit_and_match(self):
        with self.assertRaisesRegex(ValueError, "arm_side"):
            HardwareBackend({k: v for k, v in CONFIG.items() if k != "arm_side"}, TARGET, execute=False)
        with self.assertRaisesRegex(ValueError, "arm_side"):
            HardwareBackend(dict(CONFIG, hand_side="left"), TARGET, execute=False)

    def test_empty_closure_times_out_before_lift(self):
        self.hand.graspable = False
        backend = self.at_target()
        moves_before_closing = len(self.arm.moves)
        with self.assertRaisesRegex(TimeoutError, "opposing contact"):
            backend.close_hand()
        backend.abort()
        self.assertEqual(len(self.arm.moves), moves_before_closing)
        self.arm.emergency_stop.assert_called_once_with()

    def test_disconnected_loaded_arm_never_opens_or_starts_another_move(self):
        backend = self.at_target()
        backend.close_hand()
        backend.lift()
        self.arm.connected = False
        move_count = len(self.arm.moves)
        with self.assertRaisesRegex(RuntimeError, "feedback"):
            backend.lower_to_fixture()
        backend.abort()
        self.assertEqual(len(self.arm.moves), move_count)
        self.assertEqual(self.hand.cmds[-1], CLOSED)
        self.arm.emergency_stop.assert_called_once_with()

    def test_untrusted_current_limit_echo_prevents_opening(self):
        backend = self.start()
        self.hand.limit_origin = "command_cache"
        with self.assertRaisesRegex(RuntimeError, "echo mismatch"):
            backend.open_hand()
        self.assertEqual(self.hand.cmds, [])

    def test_limit_dispatch_alone_is_insufficient(self):
        backend = self.start()
        self.hand.limit_stage = "dispatched"
        with self.assertRaisesRegex(RuntimeError, "acknowledge"):
            backend.open_hand()
        self.assertEqual(self.hand.cmds, [])

    def test_arm_drift_during_visual_guard_inhibits_closure(self):
        backend = self.at_target()
        self.arm.angles[0] += .01
        with self.assertRaisesRegex(RuntimeError, "stationary waypoint"):
            backend.close_hand()
        self.assertEqual(self.hand.cmds, [OPEN])

    def test_lost_grip_before_return_stops_before_descent(self):
        backend = self.at_target()
        backend.close_hand()
        backend.lift()
        self.hand.holding = False
        move_count = len(self.arm.moves)
        with self.assertRaisesRegex(RuntimeError, "grip evidence lost"):
            backend.lower_to_fixture()
        backend.abort()
        self.assertEqual(len(self.arm.moves), move_count)
        self.assertEqual(self.hand.cmds[-1], CLOSED)

    def test_trace_records_every_command_and_keeps_feedback_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            with session("fixed-test", route="fixed", root=Path(directory)):
                backend = self.start()
                backend.open_hand()
                backend.approach()
                backend.descend()
                backend.close_hand()
                backend.lift()
                backend.verify_lift()
                backend.lower_to_fixture()
                backend.finish()
            trace = next(Path(directory).rglob("execution.tlog"))
            records = list(read_tlog(trace))
            commands = [r for r in records if r["kind"] == "arm_joints_command"]
            feedback = [r for r in records if r["kind"] == "arm_joints_feedback"]
            hand_commands = [r for r in records if r["kind"] == "hand_command"]
            self.assertEqual(len(commands), len(self.arm.moves))
            self.assertGreater(len(feedback), 0)
            self.assertGreaterEqual(len(hand_commands), 2)
            result = next(Path(directory).rglob("result.json"))
            self.assertIn('"outcome":"ok"', result.read_text(encoding="utf-8"))
