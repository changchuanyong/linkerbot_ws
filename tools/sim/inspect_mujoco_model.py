#!/usr/bin/env python3
"""Load and inspect the local A7+O6 MuJoCo scene without actuating it."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import runlog

import argparse
import os
from pathlib import Path


REQUIRED_JOINTS = (
    "arm_right_R1_Joint",
    "arm_right_R7_Joint",
    "hand_right_rh_thumb_cmc_yaw",
    "hand_right_rh_pinky_dip",
    "dn110_free_joint",
)
REQUIRED_BODIES = ("dn110_pipe",)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default=os.environ.get("A7_O6_MJCF"),
        help="Path to a7_o6_dn110.xml (or set A7_O6_MJCF)",
    )
    args = parser.parse_args()
    if not args.model:
        parser.error("provide --model or set A7_O6_MJCF")

    model_path = Path(args.model).expanduser().resolve()
    if not model_path.is_file():
        parser.error(f"MuJoCo model file does not exist: {model_path}")

    try:
        import mujoco
    except ImportError:
        print(
            "MuJoCo is not installed in this Python environment. "
            "Install it in the dedicated simulation environment.",
            file=sys.stderr,
        )
        return 2

    try:
        model = mujoco.MjModel.from_xml_path(str(model_path))
    except Exception as error:  # MuJoCo exposes several XML/asset exception types.
        print(f"MuJoCo could not load {model_path}: {error}", file=sys.stderr)
        return 1

    missing_joints = [
        name
        for name in REQUIRED_JOINTS
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) < 0
    ]
    missing_bodies = [
        name
        for name in REQUIRED_BODIES
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) < 0
    ]
    if missing_joints or missing_bodies:
        print(
            f"Unexpected model: missing joints={missing_joints}, bodies={missing_bodies}",
            file=sys.stderr,
        )
        return 1

    print(f"Loaded: {model_path}")
    print(f"MuJoCo: {mujoco.__version__}")
    print(f"nq={model.nq}, nv={model.nv}, nu={model.nu}, nbody={model.nbody}, ngeom={model.ngeom}")
    print("Right-arm joints:")
    for joint_id in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        if name and name.startswith("arm_right_R"):
            print(f"  {name}")
    print("Actuators:")
    for actuator_id in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_id)
        print(f"  {actuator_id}: {name or '<unnamed>'}")
    print("This was a load-only check; no simulation steps or control inputs were applied.")
    return 0


if __name__ == "__main__":
    with runlog.session('inspect_mujoco_model'):
        raise SystemExit(main())
