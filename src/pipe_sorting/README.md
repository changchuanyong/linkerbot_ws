# pipe_sorting

`pipe_sorting` connects the existing `/fdpose/pose` `PoseStamped` stream to an
A7-base TCP candidate and an optional **read-only** A7 IK/FK check. It does not
enable the arm, send motion commands, or control the gripper.

## Field configuration required

Do not use identity matrices or values copied from another camera/arm. Calibrate
and independently verify both transforms first:

- `base_from_camera`: measured `T_base_camera`, camera optical frame to the
  A7 SDK's right-arm `Base_Link`, row-major 4x4, translation in metres.
- `target_from_tcp`: measured/design-reviewed `T_target_tcp`, detected pipe
  target frame to the desired gripper TCP, row-major 4x4, metres.
- `expected_camera_frame`: exact `header.frame_id` reported by `/fdpose/pose`.
- `arm_tcp_offset_m`: flange-to-tool TCP offset used by the A7 SDK's FK/IK
  model; required only when `arm_ik_precheck` is enabled.

Copy `config/pipe_sorting.example.yaml` to the ignored
`config/local/pipe_sorting.yaml`, fill in calibrated values, and set
`calibration_validated: true` only after checking the transform direction,
units, target-frame convention, and hand-eye result on the physical setup. The
example intentionally refuses to start.

## Run the bridge

Use the A7 venv that has ROS 2 Jazzy system packages and the pinned SDK installed.
Keep the fdpose process in its GPU environment, on the same ROS domain. First
verify `ros2 topic echo /fdpose/pose --once` and record its exact frame ID.

```bash
cd "$HOME/linkerbot_ws"
source /opt/ros/jazzy/setup.bash
A7_PY="$HOME/.venvs/linkerbot-arm-jazzy/bin/python"
export PYTHONPATH="$PWD/src/pipe_sorting${PYTHONPATH:+:$PYTHONPATH}"
"$A7_PY" -m pipe_sorting.pose_bridge \
  --ros-args --params-file config/local/pipe_sorting.yaml
```

The bridge republishes fresh candidates on `/pipe_sorting/candidate_tcp` in
`Base_Link`, preserving the observation timestamp. It rejects zero/old/future
stamps, an unexpected camera frame, invalid quaternions, and malformed rigid
transforms. `/pipe_sorting/status` reports rejections and readiness.

To read the A7 joint feedback and run at most the configured IK/FK check rate,
set `arm_ik_precheck: true`, supply the verified `can_interface` and calibrated
`arm_tcp_offset_m`, then start with the arm in the approved safe state and the
CAN bus free of other controller processes. The A7 SDK connection polls
feedback; this check never enables or moves the arm.

## Not yet a conveyor pick controller

A valid candidate/IK result only proves a transformed pose and a kinematic
solution. It does not compensate for FoundationPose latency, predict the pipe's
future intercept, avoid collisions, validate grasp force, or operate O6. Since
the conveyor cannot stop and has no encoder, do not feed these candidates into
motion commands. First validate camera-to-base calibration and live tracking;
then measure belt speed/pose latency and implement a separately gated intercept,
workspace/collision checks, and supervised grasp sequence.
