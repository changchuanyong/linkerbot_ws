#!/usr/bin/env bash

set -eo pipefail
WORKSPACE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WORKSPACE"
source "${FDPOSE_ROS_SETUP:-/opt/ros/jazzy/setup.bash}"
export PYTHONDONTWRITEBYTECODE=1

timeout --signal=INT 180s "${A7_PY:-$WORKSPACE/.venvs/linkerbot-arm-jazzy/bin/python}" -u - <<'PY'
import math
import sys
import time

sys.path.insert(0, "tools")
from workspace_sdk import use_sdk
use_sdk("arm")
from linkerbot_arm import A7
from goto_pose import _settle

from can_identity import resolve_arm

arm = A7(
    side="left",
    interface_name=resolve_arm("can_left_arm", "left"),
    tcp_offset=[0.0, 0.0, 0.0],
    world_frame="urdf",
)
enable_requested = False

try:
    a = list(arm.get_angles())
    time.sleep(0.3)
    b = list(arm.get_angles())
    print("before:", [round(q, 5) for q in b], flush=True)

    if len(b) != 7 or not all(math.isfinite(q) for q in b):
        raise RuntimeError("invalid feedback")
    if max(abs(x - y) for x, y in zip(a, b)) > 0.02:
        raise RuntimeError("feedback not stable")
    if not all(lo <= 0 <= hi for lo, hi in arm.get_joint_limits()):
        raise RuntimeError("zero outside limits")
    if not _settle(arm, 8.0):
        raise RuntimeError("not settled before homing")

    enable_requested = True
    arm.enable()
    arm.set_velocities([0.08] * 7)
    arm.set_accelerations([1.0] * 7)
    print("homing at 0.08 rad/s", flush=True)
    arm.home(blocking=True)

    if not _settle(arm, 8.0):
        raise RuntimeError("not settled after homing")

    result = list(arm.get_angles())
    print("at home:", [round(q, 5) for q in result], flush=True)
    if max(map(abs, result)) > 0.04:
        raise RuntimeError("home tolerance not met")

except BaseException:
    if enable_requested:
        try:
            arm.emergency_stop()
        except Exception as e:
            print("stop failed:", e, flush=True)
    raise

finally:
    try:
        if enable_requested:
            arm.disable()
            print("disabled", flush=True)
    finally:
        arm.close()
PY
