"""Controller safety rails against FakeArm/FakeHand (no CAN, no ROS)."""
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rua_harness.real.linkerbot_a7.controller import A7O6Controller, MotionDisabled
from rua_harness.real.linkerbot_a7.table_guard import GuardRefused

EXAMPLE = Path(__file__).resolve().parents[1] / "harness" / "config" / "linkerbot_a7.example.json"


class FakePose(SimpleNamespace):
    @classmethod
    def from_list(cls, values):
        x, y, z, rx, ry, rz = values
        return cls(x=x, y=y, z=z, rx=rx, ry=ry, rz=rz)


def _pose6(T):
    from scipy.spatial.transform import Rotation

    rz, ry, rx = Rotation.from_matrix(T[:3, :3]).as_euler("zyx")
    return [*T[:3, 3], rx, ry, rz]


MOUNT = np.asarray(json.loads(EXAMPLE.read_text(encoding="utf-8"))["tcp"]["T_flange_tcp"])


class FakeArm:
    """Perfect kinematics in the SDK flange frame (tcp_offset=0).

    Joints encode the flange pose [x, y, z, rx, ry, rz, 0]; the controller
    composes T_flange_tcp on top, exactly like the real SDK.
    """

    def __init__(self, start_tcp, *, reachable=True, move_error=None, flip=False):
        self.q = _pose6(np.asarray(start_tcp) @ np.linalg.inv(MOUNT)) + [0.0]
        self.reachable = reachable
        self.flip = flip
        self.move_error = move_error
        self.enabled = False
        self.enable_calls = 0
        self.move_calls = 0
        self.estop_calls = 0
        self.disabled = False
        self.closed = False

    def get_pose(self):
        return FakePose.from_list(self.q[:6])

    def get_angles(self):
        return list(self.q)

    def get_feedback(self):
        return SimpleNamespace(is_fresh=lambda age: True,
                               joints=[SimpleNamespace(velocity=0.0)] * 7)

    def get_joint_limits(self):
        return [(-3.0, 3.0)] * 7

    def inverse_kinematics(self, target, current_angles=None):
        if not self.reachable:
            raise RuntimeError("no convergence")
        # joint 6 is the redundant free axis; a configuration flip shows up as
        # a large jump there while FK (first 6) still matches the target
        free = 0.5 if (self.flip and target.x > 0.35) else 0.0  # flange-frame x
        return [target.x, target.y, target.z, target.rx, target.ry, target.rz, free]

    def forward_kinematics(self, joints):
        return FakePose.from_list(joints[:6])

    def enable(self):
        self.enabled = True
        self.enable_calls += 1

    def disable(self):
        self.disabled = True

    def set_velocities(self, values):
        pass

    def set_accelerations(self, values):
        pass

    def move_l(self, target, **kwargs):
        if self.move_error:
            raise self.move_error
        self.move_calls += 1
        self.q = [target.x, target.y, target.z, target.rx, target.ry, target.rz, 0.0]

    def emergency_stop(self):
        self.estop_calls += 1

    def close(self):
        self.closed = True


class FakeHand:
    def __init__(self, *, stall=False, never_move=False):
        self.percent = [100.0] * 6
        self.stall = stall
        self.never_move = never_move
        self.closed = False

    def get_angles(self, timeout=None):
        return SimpleNamespace(percent=list(self.percent))

    def set_speeds(self, values):
        return SimpleNamespace(wait=lambda timeout=None: True)

    def set_percent_angles(self, target):
        if self.never_move:
            pass
        elif self.stall:
            self.percent = [min(100.0, t + 6.0) for t in target]
        else:
            self.percent = list(target)
        return SimpleNamespace(wait=lambda timeout=None: True)

    def close(self):
        self.closed = True


def _config(validated=True, **overrides):
    config = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    if validated:
        config["calibration_review"] = {"status": "validated", "reason": "test"}
    config["gripper"]["timeout_s"] = 0.6
    config.update(overrides)
    return config


def _controller(config, arm, hand, **kwargs):
    return A7O6Controller(config, arm_factory=lambda c: arm, hand_factory=lambda c: hand,
                          pose_factory=FakePose, **kwargs)


def _tcp(x, y, z, pitch=90.0, yaw=0.0):
    from rua_harness.real.linkerbot_a7 import pose_bridge as pb

    return pb.tcp_pose([x, y, z], pitch, yaw, 0.0)


START = _tcp(0.4, 0.2, 0.3)


def test_readonly_gate():
    arm, hand = FakeArm(START), FakeHand()
    ctrl = _controller(_config(), arm, hand, allow_motion=False)
    ctrl.open_readonly()
    with pytest.raises(MotionDisabled):
        ctrl.goto(_tcp(0.4, 0.2, 0.33))
    assert arm.enable_calls == 0
    with pytest.raises(MotionDisabled):
        ctrl.gripper(0)


def test_calibration_gate():
    arm, hand = FakeArm(START), FakeHand()
    ctrl = _controller(_config(validated=False), arm, hand, allow_motion=True)
    ctrl.open_readonly()
    with pytest.raises(MotionDisabled, match="calibration_review"):
        ctrl.goto(_tcp(0.4, 0.2, 0.33))


def test_dry_run_preflight_no_enable():
    arm, hand = FakeArm(START), FakeHand()
    ctrl = _controller(_config(), arm, hand, allow_motion=False)
    ctrl.open_readonly()
    result = ctrl.goto(_tcp(0.4, 0.2, 0.33), dry_run=True)
    assert result["reached"] is True
    assert result["moved"] is False
    assert arm.enable_calls == 0


def test_goto_reached():
    arm, hand = FakeArm(START), FakeHand()
    ctrl = _controller(_config(), arm, hand, allow_motion=True)
    ctrl.open_readonly()
    result = ctrl.goto(_tcp(0.42, 0.2, 0.3))
    assert result["moved"] is True and result["reached"] is True
    assert result["err_m"] < 1e-6
    assert arm.enable_calls == 1
    assert arm.move_calls >= 1
    snap = ctrl.snapshot()
    assert np.allclose(snap["tcp"][:3, 3], [0.42, 0.2, 0.3], atol=1e-6)


def test_ik_unreachable_no_motion():
    arm, hand = FakeArm(START, reachable=False), FakeHand()
    ctrl = _controller(_config(), arm, hand, allow_motion=True)
    ctrl.open_readonly()
    result = ctrl.goto(_tcp(0.42, 0.2, 0.3))
    assert result["moved"] is False
    assert result["reach"]["ok"] is False
    assert arm.enable_calls == 0


def test_joint_jump_refused():
    arm, hand = FakeArm(START, flip=True), FakeHand()
    ctrl = _controller(_config(), arm, hand, allow_motion=True)
    ctrl.open_readonly()
    result = ctrl.goto(_tcp(0.42, 0.2, 0.3))  # IK flips redundant joint by 0.5 rad
    assert result["moved"] is False
    assert "joint jump" in result["reach"]["why"]
    assert arm.enable_calls == 0


def test_guard_refuses_out_of_box():
    arm, hand = FakeArm(START), FakeHand()
    ctrl = _controller(_config(), arm, hand, allow_motion=True)
    ctrl.open_readonly()
    with pytest.raises(GuardRefused):
        ctrl.goto(_tcp(0.7, 0.2, 0.3))
    assert arm.enable_calls == 0


def test_motion_failure_latches_and_estops():
    arm, hand = FakeArm(START, move_error=RuntimeError("drive fault")), FakeHand()
    ctrl = _controller(_config(), arm, hand, allow_motion=True)
    ctrl.open_readonly()
    with pytest.raises(RuntimeError, match="drive fault"):
        ctrl.goto(_tcp(0.42, 0.2, 0.3))
    assert arm.estop_calls == 1
    assert ctrl.failure
    with pytest.raises(RuntimeError, match="latched failure"):
        ctrl.goto(_tcp(0.4, 0.2, 0.3))


def test_gripper_open_close():
    arm, hand = FakeArm(START), FakeHand()
    ctrl = _controller(_config(), arm, hand, allow_motion=True)
    ctrl.open_readonly()
    opened = ctrl.gripper(1)
    assert opened["percent"] == [100.0] * 6
    closed = ctrl.gripper(0)
    assert closed["percent"] == [40.0, 7.0, 0.0, 0.0, 0.0, 0.0]
    assert closed["reached"] is True
    assert closed["holding"] is False  # empty hand reached full flexion
    with pytest.raises(ValueError):
        ctrl.gripper(0.5)


def test_gripper_stall_reports_holding():
    arm, hand = FakeArm(START), FakeHand(stall=True)
    config = _config()
    config["gripper"]["timeout_s"] = 6.0  # close_o6 stall detection needs >=5s
    ctrl = _controller(config, arm, hand, allow_motion=True)
    ctrl.open_readonly()
    result = ctrl.gripper(0)
    assert result["reached"] is False
    assert result["holding"] is True


def test_close_skips_disable_when_holding():
    arm, hand = FakeArm(START), FakeHand(stall=True)
    config = _config()
    config["gripper"]["timeout_s"] = 6.0
    ctrl = _controller(config, arm, hand, allow_motion=True)
    ctrl.open_readonly()
    ctrl.goto(_tcp(0.42, 0.2, 0.3))
    ctrl.gripper(0)
    ctrl.close()
    assert arm.disabled is False
    assert arm.closed is True and hand.closed is True


def test_close_disables_when_empty():
    arm, hand = FakeArm(START), FakeHand()
    ctrl = _controller(_config(), arm, hand, allow_motion=True)
    ctrl.open_readonly()
    ctrl.goto(_tcp(0.42, 0.2, 0.3))
    ctrl.close()
    assert arm.disabled is True


def test_stop_owned_execution_confirms():
    arm, hand = FakeArm(START), FakeHand()
    ctrl = _controller(_config(), arm, hand, allow_motion=True)
    ctrl.open_readonly()
    result = ctrl.stop_owned_execution()
    assert result["confirmed"] is True and result["status"] == "stopped"
    assert arm.estop_calls == 1


def test_stop_owned_execution_not_opened():
    ctrl = _controller(_config(), FakeArm(START), FakeHand(), allow_motion=True)
    result = ctrl.stop_owned_execution()
    assert result == {"status": "controller_not_opened", "confirmed": True}


def test_gripper_in_flight_timing():
    arm, hand = FakeArm(START), FakeHand()
    ctrl = _controller(_config(), arm, hand, allow_motion=True)
    ctrl.open_readonly()
    seen = {}
    orig = hand.set_percent_angles

    def spy(target):
        seen["during"] = ctrl.gripper_in_flight
        return orig(target)

    hand.set_percent_angles = spy
    assert ctrl.gripper_in_flight is False
    ctrl.gripper(0)
    assert seen["during"] is True
    assert ctrl.gripper_in_flight is False


def test_home_requires_set():
    arm, hand = FakeArm(START), FakeHand()
    ctrl = _controller(_config(), arm, hand, allow_motion=True)
    ctrl.open_readonly()
    with pytest.raises(RuntimeError, match="home pose not set"):
        ctrl.home()
    ctrl.set_home(START)
    result = ctrl.home()
    assert result["reached"] is True