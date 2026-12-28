#!/usr/bin/env python3
"""Generate the Fast-RUA linkerbot_a7.local.json from the field calibration.

Reads camera_calibration/calibration.json (the same file grasp_pipe.py uses),
checks side/frame consistency, composes T_flange_tcp from the official O6 palm
mount plus an operator-confirmed palm->TCP offset, and writes the local config
into the deployed Fast-RUA checkout. calibration_review stays pending until
Stage A projection/back-projection checks are signed off by hand.

    python tools/make_fastrua_config.py --capture-k     # on Spark, camera up
    python tools/make_fastrua_config.py --palm-xyz 0 0 0.09 --palm-rpy 0 0 0
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE / "tools"))

EXAMPLE = WORKSPACE / "fastrua/harness/config/linkerbot_a7.example.json"
DEFAULT_OUTPUT = WORKSPACE / "third_party/Fast-RUA/harness/config/linkerbot_a7.local.json"


def capture_k(camera_name, serial):
    import grasp_camera
    import plan_pipe_grasp as planner

    args = SimpleNamespace(
        camera_name=camera_name, serial=serial, width=848, height=480, fps=30,
        no_launch_driver=False, camera_startup_timeout=45.0, camera_timeout=15.0,
    )
    with grasp_camera.session(args):
        rgb, depth, K, meta = planner.capture_rgbd(args)
    print(f"[config] captured K from {meta['frame_id']}: fx={K[0,0]:.2f} fy={K[1,1]:.2f} "
          f"cx={K[0,2]:.2f} cy={K[1,2]:.2f}")
    return K


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--calibration", type=Path,
                    default=WORKSPACE / "camera_calibration/calibration.json")
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--side", default="left", choices=("left",))
    ap.add_argument("--camera-frame", default="gemini_color_optical_frame")
    ap.add_argument("--camera-name", default="gemini")
    ap.add_argument("--serial", default="CP2C5630002S")
    ap.add_argument("--palm-xyz", type=float, nargs=3, default=[0.0, 0.0, 0.0],
                    help="palm frame -> grasp point translation (m); confirm in Stage A")
    ap.add_argument("--palm-rpy", type=float, nargs=3, default=[0.0, 0.0, 0.0],
                    help="palm frame -> grasp point URDF RPY (rad); confirm in Stage A")
    ap.add_argument("--capture-k", action="store_true",
                    help="capture one RGB-D frame and write the live intrinsics (Spark)")
    ap.add_argument("--table-z", type=float, help="table height in base frame (m)")
    args = ap.parse_args(argv)

    import plan_pipe_grasp as planner

    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    if calibration.get("robot_side") != args.side:
        raise SystemExit(f"calibration robot_side={calibration.get('robot_side')!r} != {args.side}; "
                         "re-run calibrate_eye_to_hand for the left arm first")
    if calibration.get("camera", {}).get("frame_id") != args.camera_frame:
        raise SystemExit(f"calibration frame_id={calibration.get('camera', {}).get('frame_id')!r} "
                         f"!= {args.camera_frame!r}")
    T_base_camera = planner.load_transform(args.calibration, "T_base_camera")

    reasons = []
    if calibration.get("independent_validation_passed") is not True:
        print("[warning] calibration lacks independent_validation_passed=true; robot-frame "
              "targets inherit its error. Stage A must verify before motion.", flush=True)
        reasons.append("independent_validation_passed not set in source calibration")
    reasons.append("T_palm_tcp axis alignment and grasp point must be confirmed by Stage A "
                   "to_pixel projection before any motion")

    config = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    config["workspace_root"] = str(WORKSPACE)
    config["robot"]["side"] = args.side

    T_palm_tcp = np.eye(4)
    T_palm_tcp[:3, :3] = planner._rpy_matrix(*args.palm_rpy)
    T_palm_tcp[:3, 3] = args.palm_xyz
    T_flange_tcp = planner.flange_to_palm_transform(args.side) @ T_palm_tcp
    config["tcp"]["T_palm_tcp"] = T_palm_tcp.tolist()
    config["tcp"]["T_flange_tcp"] = T_flange_tcp.tolist()

    cam = config["cameras"][0]
    cam["camera_name"] = args.camera_name
    cam["serial"] = args.serial
    cam["transform"] = T_base_camera.tolist()
    cam["calibration_source"] = str(args.calibration)
    if args.capture_k:
        cam["K"] = capture_k(args.camera_name, args.serial).tolist()
    else:
        reasons.append("K is the template placeholder; run --capture-k on Spark")

    if args.table_z is not None:
        config["table_guard"]["table_z_m"] = float(args.table_z)
    else:
        reasons.append("table_z_m is the template placeholder; measure on site")

    config["calibration_review"] = {"status": "pending_revalidation",
                                    "reason": "; ".join(reasons)}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"[config] wrote {args.output}")
    print("[config] calibration_review stays pending_revalidation until Stage A sign-off")
    return 0


if __name__ == "__main__":
    sys.exit(main())