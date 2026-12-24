#!/usr/bin/env bash
# Offline validation only: no camera launch, CAN connection or robot commands.
set -eo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --tests ) ]]; then
    echo "Usage: bash scripts/check_spark_runtime.sh [--tests]" >&2
    exit 2
fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export ROS_DOMAIN_ID="${LINKERBOT_TEST_DOMAIN:-191}" ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export FDPOSE_PYTHON="$root/.venvs/fdpose-unified/bin/python"
arm="$root/.venvs/linkerbot-arm-jazzy/bin/python"
sim="$root/.venvs/linkerbot-mujoco/bin/python"
source /opt/ros/jazzy/setup.bash
source "$root/vision/foundationpose/install/local_setup.bash"
prefix=$(ros2 pkg prefix orbbec_camera)
[[ "$prefix" == "$root/vision/foundationpose/install/"* ]] || {
    echo "Unexpected Orbbec prefix: $prefix" >&2
    exit 1
}
(cd vision/foundationpose && sha256sum --quiet -c docs/spark_runtime_resources_20261215.sha256)
bash scripts/run_foundationpose.sh --check
"$arm" - <<'PY'
from pathlib import Path
import json, sys
root = Path.cwd()
sys.path.insert(0, str(root / "tools"))
from workspace_sdk import use_sdk
use_sdk("arm")
use_sdk("hand")
import linkerbot_arm, linkerbot_hand, linkerbot_transport, orbbec_camera_msgs, pinocchio
import foundationpose_grasp as perception
import plan_pipe_grasp as planner
for module in (linkerbot_arm, linkerbot_hand, linkerbot_transport, orbbec_camera_msgs):
    path = Path(module.__file__).resolve().relative_to(root)
    print(module.__name__, path)
args = planner.parse_args([])
perception.check_workspace(args.foundationpose_python, json.loads(args.object.read_text()))
PY
"$FDPOSE_PYTHON" - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import json, sys
import cv2
import numpy as np
sys.path.insert(0, "tools")
from foundationpose_grasp import register_snapshot
sample = Path("grasp_rgbd")
info = json.loads((sample / "camera_info.json").read_text())
with TemporaryDirectory() as tmp:
    frame, output = Path(tmp) / "frame.npz", Path(tmp) / "result.json"
    np.savez(frame, rgb=cv2.cvtColor(cv2.imread(str(sample/"rgb_000001.png")), cv2.COLOR_BGR2RGB),
             depth_m=np.load(sample/"depth_m_000001.npy"), K=np.asarray(info["K"]),
             frame_id=info["frame_id"], stamp_ns=int(info["timestamp_ms"] * 1e6))
    register_snapshot(frame, output)
    result = json.loads(output.read_text())
    if result["part"] != "dn110_u009" or not result["validation"]["accepted"]:
        raise RuntimeError(result)
    print("U009 sample:", result["validation"])
PY
"$sim" tools/sim/grasp_sim.py
"$sim" - <<'PY'
import sys
from pathlib import Path
from dataclasses import fields
sys.path.insert(0, "conveyor_grasp_bundle/scripts")
from run_conveyor import SIM_ROOT
from linker_sim.backends.mujoco.backend import MujocoBackendCfg
from linker_sim.registry import load
import linker_sim.registry, linker_robot_assets, mujoco, torch
from linker_sim.backends.mujoco.backend import MujocoSimBackend
for module in (linker_sim.registry, linker_robot_assets):
    print(Path(module.__file__).resolve().relative_to(SIM_ROOT))
if "scene_xml" not in {field.name for field in fields(MujocoBackendCfg)}:
    raise RuntimeError("Missing conveyor backend patch")
name = "a7_lite_o6_dc"
backend = MujocoSimBackend(MujocoBackendCfg(
    workstations={"robot": name}, scene_xml=str(load(name).mjcf_path)))
try:
    robot = backend.robots["robot"]
    model, data = backend._model, backend._data
    print("A7 Lite + O6 compiled:", model.njnt, "joints,", model.nu, "actuators")
    arm_ids = robot.actuated_joint_ids_of("arm_left")
    hand_ids = robot.actuated_joint_ids_of("hand_left")
    for ids, expected in ((arm_ids, 7), (hand_ids, 6)):
        aids = [robot._actuator_for_joint[robot._joint_mj_ids[i]] for i in ids.tolist()]
        assert len(set(aids)) == expected and (model.actuator_gear[aids, 0] == 1).all()
    robot.write_gains("arm_left", 500., 25.)
    robot.set_joint_position_target(torch.ones(7), arm_ids)
    robot.set_joint_position_target(torch.ones(6), hand_ids)
    robot.set_joint_effort(torch.zeros(6), hand_ids)
    arm_dof = robot._dof_adr[arm_ids[0].item()]
    data.qfrc_applied[arm_dof] = 1.25
    data.ctrl[aids] = 0.25
    backend.step()
    assert (data.ctrl[aids] == 0.25).all()
    assert data.qfrc_applied[arm_dof] == 1.25
    assert 0. < data.qfrc_actuator[arm_dof] <= 60.
    print("Simulator hand takeover, arm bias and motor saturation OK")
finally:
    backend.close()
PY
if [[ "${1:-}" == --tests ]]; then
    # Append simulation/mesh dependencies after Jazzy's NumPy and OpenCV.
    "$arm" -c 'import sys, pytest
sys.path.extend([".venvs/linkerbot-mujoco/lib/python3.12/site-packages",
                 ".venvs/fdpose-unified/lib/python3.12/site-packages"])
sys.exit(pytest.main(sys.argv[1:]))' -q -rs -p no:cacheprovider --tb=short
fi
