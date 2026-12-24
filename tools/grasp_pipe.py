#!/usr/bin/env python3
"""RGB-D DN110 grasp assistant for A7 + O6.

Dry-run by default. Hardware motion requires --execute and operator confirmation.
O6 closure uses an explicit real-hand angle target; MuJoCo hand targets are not used.
"""
from __future__ import annotations

import copy
import json
import math
import os
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import foundationpose_grasp
import goto_pose as goto
import grasp_camera
import grasp_cli
import ik_parallel
import plan_pipe_grasp as planner

# replay_drag_state lives in tools/teach/
sys.path.insert(0, str(Path(__file__).resolve().parent / "teach"))
import replay_drag_state as replay
import runlog

# Keep existing grasp_pipe imports working for tests and field scripts.
from grasp_ik import (
    choose_foundationpose_orientation,
    get_pose_ik as get_pose_ik,
    nearest_cached_seed as nearest_cached_seed,
    object_pose_from_library_palm,
    palm_object_center_metrics,
    plan_library_grasp,
)
from grasp_motion import (
    classify_belt_motion,
    classify_conveyor_velocity as classify_conveyor_velocity,
    conveyor_motion_metrics,
    estimate_cartesian_motion_seconds,
    estimate_joint_motion_seconds as estimate_joint_motion_seconds,
    estimate_two_frame_motion,
    frame_interval,
    interception_wait_seconds,
    motion_reference_pose as motion_reference_pose,
    observation_stamp_seconds as observation_stamp_seconds,
    predict_object_pose,
)
from grasp_observations import (
    DEFAULT_BELT_IMAGE_SIZE as DEFAULT_BELT_IMAGE_SIZE,
    DEFAULT_BELT_ROI_PX as DEFAULT_BELT_ROI_PX,
    _x_rotation as _x_rotation,
    _yaw_rotation as _yaw_rotation,
    alternate_fast_yaw_pose,
    capture_rgbd_observation,
    default_belt_roi as default_belt_roi,
    estimate_fast_object_pose as estimate_fast_object_pose,
    fit_fast_object_pose_from_capture,
    fit_object_pose_from_capture,
    object_bbox_is_interior as object_bbox_is_interior,
    observe_component_center,
    observe_full_object_pose_when_ready,
    observe_object_pose,
    wait_for_object_observation,
)


ROOT = Path(__file__).resolve().parents[1]


def connect_o6(side, channel):
    from workspace_sdk import use_sdk
    use_sdk("hand")
    from linkerbot_hand import HandDevice
    from linkerbot_transport.can import CANTransport

    from can_identity import resolve_hand
    channel = resolve_hand(channel, side)
    hand = HandDevice(model="O6", side=side, transport=CANTransport(channel))
    hand.open()
    info = hand.get_device_info(timeout=1.0)
    if info.model != "O6" or info.side.value != side:
        hand.close()
        raise RuntimeError(f"手部身份不匹配，期望 O6/{side}，实际 {info}")
    print(f"[hand] connected O6 {side}, serial={info.serial_number}, channel={channel}", flush=True)
    return hand


def close_o6(hand, target_percent, speed, timeout, attempt=None):
    """Send a close target; return whether target reached or motion settled short."""
    before = list(hand.get_angles(timeout=1.0).percent)
    print(f"[hand] close from {np.round(before, 1).tolist()} to {target_percent}%; speed raw={speed}", flush=True)
    if attempt is not None:
        attempt.hand_feedback(before, label="before_close")
        attempt.stage("hand.close", side="left")
        attempt.hand_command(target_percent, label="close")
    speed_ack = hand.set_speeds([speed] * 6).wait(timeout=1.0)
    print(f"[hand] speed acknowledged: {speed_ack}", flush=True)
    angle_ack = hand.set_percent_angles(target_percent).wait(timeout=1.0)
    print(f"[hand] close target acknowledged: {angle_ack}; waiting for angle feedback", flush=True)

    deadline = time.monotonic() + timeout
    last_report = 0.0
    last_angles = None
    last_change = time.monotonic()
    while time.monotonic() < deadline:
        time.sleep(0.5)
        sample = hand.get_angles(timeout=1.0)
        current = list(sample.percent)
        if attempt is not None:
            attempt.hand_feedback(current, label="closing")
        if all(abs(float(actual) - target) <= 3.0
               for actual, target in zip(current, target_percent)):
            print(f"[hand] target reached: {np.round(current, 1).tolist()}%", flush=True)
            return True
        now = time.monotonic()
        rounded = tuple(round(float(value), 1) for value in current)
        if rounded != last_angles:
            last_angles = rounded
            last_change = now
        if now - last_report >= 2.0:
            try:
                currents = list(hand.get_currents(timeout=1.0).raw)
            except Exception:
                currents = None
            print(f"[hand] closing feedback={np.round(current, 1).tolist()}% current_raw={currents}", flush=True)
            last_report = now
        # Do not classify a brief low-speed plateau as a stall. If feedback has
        # remained unchanged for several seconds, stop waiting and let the human
        # inspect; this is not treated as successful grasp detection.
        if now - last_change >= 4.0 and now - (deadline - timeout) >= 5.0:
            print("[hand] feedback settled short of target; possible object contact, obstruction, or command issue.", flush=True)
            return False
    raise RuntimeError(
        "O6 闭合反馈超时。停在 grasp 位，不自动抬升；检查手部状态和目标命令"
    )


def ask(prompt: str, *, decision=None) -> None:
    try:
        input(prompt + " [Enter 继续 / Ctrl-C 中止] ")
    except EOFError as exc:
        raise RuntimeError("需要交互式终端确认；未收到确认，停止") from exc
    if decision:
        runlog.event("operator.confirm", decision=decision, accepted=True)


def wait_until_settled(arm, timeout: float) -> None:
    """Block until joint feedback is stationary; keep waiting instead of aborting."""
    attempts = 0
    while not goto._settle(arm, timeout):
        attempts += 1
        print(f"[settle] 反馈仍在变化，继续阻塞等待（累计 {attempts * timeout:.0f} s）", flush=True)


def recover_abort_home(arm, args, *, enabled, holding_object):
    """Best-effort controlled return to the configured zero pose after abort.

    This is intentionally skipped when a pipe may be held: moving an unknown
    load to zero can drop it or collide with the environment.  The caller must
    keep the arm enabled until this routine finishes or reports failure.
    """
    if not enabled:
        print("[abort-home] A7 was not enabled; no recovery motion sent.", flush=True)
        return False
    if holding_object:
        print("[abort-home] 可能仍夹持管件；为避免掉落，不自动回零。请现场急停/接管。", flush=True)
        return False
    try:
        arm.emergency_stop()
        current = list(arm.get_angles())
        target = list(args.abort_home_joints)
        path = split_joint_path(current, target, args.abort_home_step)
        print("[abort-home] Ctrl-C/SIGHUP detected; returning to zero pose "
              f"from {np.round(current, 4).tolist()} in {len(path)} segments.", flush=True)
        arm.set_velocities([args.abort_home_velocity] * goto.NUM_JOINTS)
        arm.set_accelerations([args.abort_home_acceleration] * goto.NUM_JOINTS)
        for index, waypoint in enumerate(path, start=1):
            arm.move_j(waypoint)
            wait_until_settled(arm, args.abort_home_settle_timeout)
            measured = list(arm.get_angles())
            error = max(abs(float(a) - float(b)) for a, b in zip(measured, waypoint))
            print(f"[abort-home] segment {index}/{len(path)} max error={error:.4f} rad", flush=True)
            if error > args.joint_tolerance:
                raise RuntimeError(f"abort-home joint error {error:.4f} rad exceeds tolerance")
        final = list(arm.get_angles())
        error = max(abs(float(a) - float(b)) for a, b in zip(final, target))
        if error > args.joint_tolerance:
            raise RuntimeError(f"abort-home final error {error:.4f} rad exceeds tolerance")
        print("[abort-home] reached configured zero pose; motors remain enabled for inspection.", flush=True)
        return True
    except Exception as exc:  # noqa: BLE001 - safety fallback must not mask original abort
        print(f"[abort-home] recovery failed: {exc}; leaving arm stopped for现场接管。", flush=True)
        try:
            arm.emergency_stop()
        except Exception:
            pass
        return False


def split_joint_path(q_start, q_goal, max_step):
    """Linear joint-space waypoints; each adjacent step is <= max_step rad."""
    a = np.asarray(q_start, dtype=float)
    b = np.asarray(q_goal, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("joint waypoint vectors must have the same 1-D shape")
    if not math.isfinite(max_step) or max_step <= 0:
        raise ValueError("max_step must be finite and positive")
    n = max(1, int(math.ceil(float(np.max(np.abs(b - a))) / max_step)))
    return [((1.0 - i / n) * a + (i / n) * b).tolist() for i in range(1, n + 1)]


def load_recorded_trajectory(path):
    """Load the full joint trajectory used by replay_drag_state.py."""
    source = Path(path) if path is not None else replay.latest_record()
    _, recorded = replay.load_path(source)
    return source, recorded


def build_recorded_path_waypoints(current, recorded, max_step, simplify_tolerance,
                                  max_start_delta):
    """Mirror replay_drag_state's nearest-sample -> final forward replay path."""
    current = np.asarray(current, dtype=float)
    recorded = np.asarray(recorded, dtype=float)
    if recorded.ndim != 2 or recorded.shape[1] != goto.NUM_JOINTS or len(recorded) < 2:
        raise ValueError("CSV trajectory must contain at least two 7-joint samples")
    distances = np.max(np.abs(recorded - current[None, :]), axis=1)
    nearest_index = int(np.argmin(distances))
    nearest_error = float(distances[nearest_index])
    if nearest_error > max_start_delta:
        raise RuntimeError(
            f"当前姿态离 CSV 轨迹最近点 {nearest_index} 仍有 {nearest_error:.3f} rad，"
            f"超过 --max-start-delta {max_start_delta:.3f} rad；不会自动接入"
        )
    remaining = recorded[nearest_index:]
    if len(remaining) < 2:
        raise RuntimeError("当前状态最近的是 CSV 最终点，后面没有正向轨迹可回放；请确认方向/起始姿态")
    reduced = replay.simplify_path(remaining, simplify_tolerance)
    # As in replay_drag_state, bridge current state to the nearest recorded
    # sample, then replay the recorded suffix all the way to its final sample.
    path = np.vstack((current, reduced))
    waypoints = replay.bound_steps(path, max_step)[1:]
    bridge_delta = float(np.max(np.abs(recorded[nearest_index] - current)))
    return nearest_index, nearest_error, bridge_delta, waypoints


def run_conveyor_speed_measurement(args):
    """Measure belt speed from fast RGB-D component centers only."""
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    if calibration.get("camera", {}).get("frame_id") != args.camera_frame:
        raise RuntimeError("相机 frame 与标定文件不一致")
    T_base_camera = planner.load_transform(args.calibration, "T_base_camera")

    capture_args = SimpleNamespace(
        camera_name=args.camera_name,
        camera_timeout=args.camera_timeout,
        camera_frame=args.camera_frame,
        support_z=None,
        belt_bounds=None,
    )
    observation = lambda: observe_component_center(
        args, planner, T_base_camera, capture_args)
    wait_timeout = None if args.speed_monitor else args.object_wait_timeout
    while True:
        waited_observation = lambda: wait_for_object_observation(
            observation, wait_timeout, args.object_retry_interval,
            verbose=False)

        first_wall = time.monotonic()
        first = waited_observation()
        if args.motion_observation_interval > 0.0:
            time.sleep(args.motion_observation_interval)
        second = waited_observation()
        second_wall = time.monotonic()

        dt, _ = frame_interval(first, second, first_wall, second_wall)
        if dt <= 1e-4:
            raise RuntimeError("两帧 RGB-D 时间间隔过小，无法测量传送带速度")

        motion = conveyor_motion_metrics(first[0], second[0], dt)
        if motion["speed_3d_m_s"] > args.max_object_speed:
            raise RuntimeError(
                f"RGB-D 推算传送带速度异常：{motion['speed_3d_m_s']:.3f} m/s；"
                "请检查两帧配准和相机视野")
        classify_belt_motion(args, motion["velocity_world_m_s"])
        displacement_mm = np.asarray(motion["displacement_base_m"], dtype=float) * 1000.0
        signed_axis = motion["dominant_belt_axis"]
        if signed_axis is not None:
            axis_index = {"x": 0, "y": 1}[signed_axis]
            signed_axis = ("-" if motion["velocity_world_m_s"][axis_index] < 0 else "+") + signed_axis
        else:
            signed_axis = "unknown"
        print(
            f"[speed-only] speed={motion['conveyor_speed_xy_mm_s']:.2f} mm/s; "
            f"direction=base_{signed_axis}; dt={motion['motion_frame_interval_s']:.3f} s; "
            f"displacement=[{displacement_mm[0]:.2f}, {displacement_mm[1]:.2f}, "
            f"{displacement_mm[2]:.2f}] mm",
            flush=True,
        )
        if not args.speed_monitor:
            return 0


def run(args):
    # Resolve user-provided paths before starting ROS/camera processes. This
    # also keeps old dn110mm-U009_grasp_library/... command lines working.
    args.library = planner.resolve_grasp_data_path(args.library, "library")
    args.object = planner.resolve_grasp_data_path(args.object, "object")
    with ik_parallel.session(args), grasp_camera.session(args):
        if args.measure_conveyor_speed:
            return run_conveyor_speed_measurement(args)
        return run_grasp(args)


def run_grasp(args):
    runlog.event(
        "config",
        side=args.side,
        perception=args.perception,
        execute=bool(args.execute),
        dynamic_scene=bool(args.dynamic_scene),
        hand_close_percent=list(args.hand_close_percent),
    )
    if len(args.hand_close_percent) != 6 or any(not math.isfinite(v) or not 0 <= v <= 100 for v in args.hand_close_percent):
        raise ValueError("--hand-close-percent 必须是 6 个 0..100 之间的有限值")
    if not 1 <= args.hand_speed <= 255 or args.hand_timeout <= 0:
        raise ValueError("--hand-speed 必须在 1..255，--hand-timeout 必须为正")
    # rgbd-fast/rgbd-cad always show the final palm pose.  The motion mode is
    # selected later from the measured speed; only the green interception
    # corridor is conditional on the result being genuinely dynamic.
    rgbd_pose_preview = args.perception in ("rgbd-fast", "rgbd-cad")
    preview_required = bool(
        args.execute or args.show_palm_preview or rgbd_pose_preview)
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    if preview_required and not has_display:
        raise RuntimeError(
            "抓取执行需要 RGB palm pose 预览窗口；当前没有 DISPLAY/WAYLAND_DISPLAY，"
            "请在图形终端运行或先完成显示环境配置"
        )
    if not args.execute:
        print("[SAFETY] dry-run：只做识别和 IK，不使能、不运动。真机需显式 --execute。")
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    if calibration.get("independent_validation_passed") is not True:
        # This metadata is not currently emitted by calibrate_eye_to_hand.py.
        # Do not make its absence a permanent execution gate: use the existing
        # T_base_camera transform, while clearly warning that robot-frame targets
        # inherit its calibration error. Hardware motion still requires --execute
        # and the operator's in-process safety confirmations below.
        print(
            "[warning] 标定文件没有 independent_validation_passed=true；仍使用当前 T_base_camera。"
            "机器人坐标目标可能有偏差，请确认抓取区域、路径间隙并准备急停。",
            flush=True,
        )
    residuals = calibration.get("residuals", {})
    if residuals:
        trans_rms = residuals.get("translation_rms_m")
        rot_rms = residuals.get("rotation_rms_rad")
        if trans_rms is not None or rot_rms is not None:
            trans_text = f"{float(trans_rms) * 1000:.1f} mm" if trans_rms is not None else "n/a"
            rot_text = f"{math.degrees(float(rot_rms)):.2f} deg" if rot_rms is not None else "n/a"
            print(f"[calibration] saved residual RMS: translation={trans_text}, rotation={rot_text}", flush=True)
    if calibration.get("camera", {}).get("frame_id") != args.camera_frame:
        raise RuntimeError("相机 frame 与标定文件不一致")
    T_base_camera = planner.load_transform(args.calibration, "T_base_camera")
    library = json.loads(args.library.read_text(encoding="utf-8"))
    object_data = json.loads(args.object.read_text(encoding="utf-8"))
    if library.get("hand_side") != args.side:
        raise RuntimeError(f"抓取库 hand_side={library.get('hand_side')} 与 --side={args.side} 不匹配")
    if calibration.get("robot_side") != args.side:
        raise RuntimeError(f"标定 robot_side={calibration.get('robot_side')} 与 --side={args.side} 不匹配")
    calibration_tcp = calibration.get("tcp_offset_m")
    try:
        tcp_matches = len(calibration_tcp) == 3 and all(
            abs(float(a) - float(b)) <= 1e-9 for a, b in zip(calibration_tcp, args.tcp))
    except (TypeError, ValueError):
        tcp_matches = False
    if not tcp_matches:
        raise RuntimeError(f"标定 tcp_offset_m={calibration_tcp} 与 --tcp={args.tcp} 不匹配")
    if library.get("object_id") != object_data.get("object_id"):
        raise RuntimeError("抓取库与物体几何 ID 不匹配")
    if library.get("frames", {}).get("palm_frame") != "lh_hand_base_link (wrist_mount origin)":
        raise RuntimeError("抓取库 palm frame 不匹配")
    if args.perception == "foundationpose":
        foundationpose_grasp.check_workspace(args.foundationpose_python, object_data)

    try:
        from workspace_sdk import use_sdk
        use_sdk("arm")
        from linkerbot_arm import A7, Pose
    except ImportError as exc:
        raise RuntimeError(f"无法加载工作区 A7 SDK：{exc}") from exc
    from can_identity import resolve_arm
    can = resolve_arm(args.can, args.side)
    arm = A7(side=args.side, interface_name=can,
             tcp_offset=list(args.tcp), world_frame="urdf")
    enabled = False
    holding_object = False
    hand = None
    abort_state = {"requested": False, "signal": None}
    previous_handlers = {}
    attempt = runlog.begin_grasp("dynamic")
    attempt_outcome = "error"

    def request_abort(signum, _frame):
        abort_state["requested"] = True
        abort_state["signal"] = signum
        raise KeyboardInterrupt

    try:
        for signum in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
            previous_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, request_abort)
        hand = connect_o6(args.side, args.hand_can)
        hand_angles = hand.get_angles(timeout=1.0)
        print(f"[hand] initial angles percent={np.round(hand_angles.percent, 1).tolist()}", flush=True)
        live_start = list(arm.get_angles())
        state_file, recorded_path = load_recorded_trajectory(args.start_state_csv)
        recorded_final = recorded_path[-1].tolist()
        limits = arm.get_joint_limits()
        nearest_index, nearest_error, bridge_delta, stage_waypoints = build_recorded_path_waypoints(
            live_start, recorded_path, args.max_joint_delta,
            args.simplify_tolerance, args.max_start_delta)
        for i, (low, high) in enumerate(limits):
            if np.any(stage_waypoints[:, i] < low) or np.any(stage_waypoints[:, i] > high):
                raise RuntimeError(f"CSV 回放路点第 {i+1} 关节超出 SDK 关节限位 [{low:.3f}, {high:.3f}] rad")
        print(f"[robot] live joints before staging: {np.round(live_start, 4).tolist()}", flush=True)
        print(f"[state] CSV trajectory: {state_file}; recorded={len(recorded_path)} samples; "
              f"nearest sample={nearest_index}; nearest error={nearest_error:.3f} rad; "
              f"bridge={bridge_delta:.3f} rad; replay waypoints={len(stage_waypoints)}; "
              f"final state={np.round(recorded_final, 4).tolist()}", flush=True)

        def stage_to_recorded_state():
            """Replay the CSV suffix from nearest sample to final state."""
            attempt.stage("stage_to_recorded_state", side=args.side)
            attempt.arm_feedback(live_start, label="staging_start", side=args.side)
            arm.set_velocities([args.velocity] * goto.NUM_JOINTS)
            arm.set_accelerations([args.acceleration] * goto.NUM_JOINTS)
            for idx, q_waypoint in enumerate(stage_waypoints, start=1):
                try:
                    attempt.arm_command(q_waypoint.tolist(), label=f"stage_{idx}", side=args.side)
                    arm.move_j(q_waypoint.tolist())
                except Exception:
                    if not holding_object:
                        try: arm.emergency_stop()
                        except Exception: pass
                    else:
                        print("[SAFETY] 可能正在承载物体；未发送可能导致掉落的自动急停，请立即现场接管。", flush=True)
                    raise
                wait_until_settled(arm, args.settle_timeout)
                measured = list(arm.get_angles())
                attempt.arm_feedback(measured, label=f"stage_{idx}", side=args.side)
                err = max(abs(float(a)-float(b)) for a,b in zip(measured, q_waypoint))
                print(f"[state] segment {idx}/{len(stage_waypoints)} joint error={err:.4f} rad", flush=True)
                if err > args.joint_tolerance:
                    raise RuntimeError(f"前往记录最终状态第 {idx} 段关节误差超限")
            measured = list(arm.get_angles())
            final_err = max(abs(float(a)-float(b)) for a,b in zip(measured, recorded_final))
            if final_err > args.joint_tolerance:
                raise RuntimeError(f"未到达 CSV 最终状态：最大关节误差 {final_err:.4f} rad")
            print("[state] 已按 CSV 轨迹正向回放到最终 state。", flush=True)
            return measured

        # Do not spend camera/IK time while the arm is still moving to the
        # recorded endpoint.  The target is allowed to enter the camera view
        # only after the arm is ready to reach it.
        if args.execute:
            ask("确认左臂到记录最终状态的路径无障碍、工作区无人、急停可触达。先移动到记录姿态；到位后开始等待管道", decision="stage_to_recorded_state")
            arm.enable(); enabled = True
            current = stage_to_recorded_state()
            print("[state] 已到达 CSV 最终 state；现在启动目标检测和运动预测。", flush=True)
        else:
            current = list(recorded_final)
            print("[dry-run] 不移动机械臂；假定当前已经位于 CSV 最终 state。", flush=True)

        print("[robot] IK seed joints:", np.round(current, 4).tolist(), flush=True)

        sys.path.insert(0, str(ROOT / "conveyor_grasp_bundle/scripts"))
        from conveyor_dn110 import fit_elbow, geometry
        capture_args = SimpleNamespace(camera_name=args.camera_name,
                                       camera_timeout=args.camera_timeout,
                                       camera_frame=args.camera_frame,
                                       support_z=None, belt_bounds=None)
        perception_started = time.monotonic()
        fast_observation = lambda: observe_component_center(
            args, planner, T_base_camera, capture_args)
        if args.perception == "rgbd-cad":
            # Capture once, gate on that frame, and fit CAD on the same points.
            # A second capture here could miss the moving pipe while fit_elbow
            # is running.
            rgbd_capture = lambda: capture_rgbd_observation(
                args, planner, T_base_camera, capture_args, verbose=False)
            fit_capture = lambda captured: fit_object_pose_from_capture(
                args, fit_elbow, T_base_camera, captured)
            observation = lambda: fit_capture(rgbd_capture())
            gated_observation = lambda: observe_full_object_pose_when_ready(
                args, rgbd_capture, fit_capture)
        elif args.perception == "rgbd-fast":
            rgbd_capture = lambda: capture_rgbd_observation(
                args, planner, T_base_camera, capture_args, verbose=False)
            # Use the cached U009 collision vertices for the support-height
            # calculation.  This is only a 70 ms one-time geometry load and
            # avoids putting the CAD bounds box at the belt while the real
            # elbow has a different lowest point after its resting roll.
            fast_model_vertices = geometry()[1]
            fast_pose_capture = lambda captured: fit_fast_object_pose_from_capture(
                args, T_base_camera, object_data, captured,
                model_vertices=fast_model_vertices)
            observation = lambda: fast_pose_capture(rgbd_capture())
            gated_observation = observation
        else:
            observation = lambda: observe_object_pose(
                args, planner, fit_elbow, T_base_camera, object_data, capture_args,
                geometry()[1])
            gated_observation = observation
        waited_observation = lambda: wait_for_object_observation(
            gated_observation, args.object_wait_timeout, args.object_retry_interval)
        print("[perception] 机械臂已就位，等待管道进入相机视野。", flush=True)
        # After a full CAD fit, sample the next RGB-D frame directly.  Do not
        # wait for an arbitrary later component, which could be a different
        # conveyor item and would corrupt the velocity estimate.
        second_observer = (fast_observation
                           if args.dynamic_scene
                           and args.perception in ("rgbd-cad", "rgbd-fast")
                           else None)
        observed_object_pose, motion_velocity, latest_observation, motion_dt = (
            estimate_two_frame_motion(args, waited_observation, second_observer))
        T_base_object, evidence, rgb, depth, K, fit = latest_observation
        motion_state = classify_belt_motion(args, motion_velocity)
        dynamic_motion_active = bool(
            args.dynamic_scene and motion_state["state"] == "moving")
        dynamic_preview = dynamic_motion_active
        preview_required = bool(
            args.execute or args.show_palm_preview or rgbd_pose_preview
            or dynamic_preview)
        if dynamic_preview and not has_display:
            raise RuntimeError(
                "动态 RGB-D 拦截预览需要 DISPLAY/WAYLAND_DISPLAY；"
                "请在图形终端运行或显式使用 --static-scene")
        if dynamic_motion_active:
            # Generate palm targets at the estimated future contact pose. The
            # second frame is acquired only after the object has appeared.
            T_base_object = predict_object_pose(
                observed_object_pose, motion_velocity, args.motion_prediction_horizon)
            evidence["prediction_horizon_s"] = float(args.motion_prediction_horizon)
            evidence["predicted_object_pose_world"] = T_base_object.tolist()
            print("[motion]", json.dumps({
                "frame_interval_s": motion_dt,
                "velocity_world_m_s": motion_velocity.tolist(),
                "prediction_horizon_s": args.motion_prediction_horizon,
                "predicted_translation_m": T_base_object[:3, 3].tolist(),
            }, ensure_ascii=False), flush=True)
        else:
            evidence["dynamic_scene"] = False

        if args.perception == "foundationpose":
            T_base_object, selected_orientation, orientation_scores = choose_foundationpose_orientation(
                arm, Pose, T_base_object, library, object_data, args.side, args.tcp,
                current, limits, args.orientation_hypothesis, args.orientation_probe_limit)
            evidence["orientation_hypothesis"] = selected_orientation
            evidence["orientation_probe_scores"] = orientation_scores
        print("[timing] perception:", json.dumps({
            "seconds": round(time.monotonic() - perception_started, 3),
            "mode": args.perception,
            "dynamic_scene": dynamic_motion_active,
        }, ensure_ascii=False), flush=True)

        # RGB-D PCA gives an unoriented major axis. In a dynamic scene, a
        # wrong 180-degree representative can make every palm pose miss the
        # arm workspace even though the same rgbd-fast pipeline succeeds for
        # another static orientation. Probe both hypotheses with the requested
        # ten-candidate shortlist before widening to the full pool.
        print("[plan] starting time-aware IK search after motion estimate", flush=True)
        plan_attempts = [("configured", T_base_object, observed_object_pose)]
        fast_yaw_auto_enabled = (
            args.perception == "rgbd-fast" and dynamic_motion_active
            and args.fast_yaw_hypothesis in ("auto", "alternate")
        )
        if fast_yaw_auto_enabled:
            alternate_predicted = alternate_fast_yaw_pose(T_base_object, object_data)
            alternate_observed = alternate_fast_yaw_pose(observed_object_pose, object_data)
            plan_attempts = (
                [("alternate", alternate_predicted, alternate_observed)]
                if args.fast_yaw_hypothesis == "alternate"
                else [("configured", T_base_object, observed_object_pose),
                      ("alternate", alternate_predicted, alternate_observed)]
            )

        first_plan_error = None
        selected_hypothesis = "configured"
        planning_elapsed = 0.0

        def show_intercept_failure_preview(preview_pose, preview_observed):
            """Expose the interception geometry when IK rejects every pose."""
            if (not dynamic_motion_active or args.intercept_palm_xy is None
                    or not has_display):
                if dynamic_motion_active and args.intercept_palm_xy is not None:
                    print("[preview] IK 失败，但当前没有 DISPLAY/WAYLAND_DISPLAY；"
                          "跳过拦截位置图像预览。", flush=True)
                return
            observed_center = evidence.get("component_center_base_m")
            predicted_center = None
            if observed_center is not None:
                predicted_center = (np.asarray(observed_center, dtype=float)
                                    + motion_velocity * float(args.motion_prediction_horizon))
            # Project the palm corridor at the median height of the library
            # palm poses.  This is a better diagnostic plane than the CAD
            # object origin, whose image projection may sit at the pipe edge.
            palm_z = []
            try:
                for _, palm, _ in planner.library_poses(
                        preview_pose, library, object_data):
                    palm = np.asarray(palm, dtype=float)
                    if palm.shape == (4, 4) and np.isfinite(palm).all():
                        palm_z.append(float(palm[2, 3]))
            except Exception:
                palm_z = []
            intercept_z = float(np.median(palm_z)) if palm_z else None
            try:
                confirmed = planner.show_intercept_preview(
                    T_base_camera, preview_pose, preview_observed,
                    args.intercept_palm_xy,
                    evidence.get("component_bbox_xywh"),
                    args.camera_name, args.camera_frame, args.camera_timeout,
                    observed_center_base=observed_center,
                    predicted_center_base=predicted_center,
                    intercept_z_base_m=intercept_z,
                    require_enter=True,
                )
                if not confirmed:
                    print("[preview] 已关闭拦截位置预览。", flush=True)
            except Exception as preview_error:  # noqa: BLE001 - preserve IK error
                print(f"[preview] 拦截位置预览失败：{preview_error}", flush=True)

        for hypothesis_name, hypothesis_predicted, hypothesis_observed in plan_attempts:
            trial_args = args
            # In auto mode, do not spend 30 seconds widening the first yaw
            # branch before giving the other PCA branch a chance.
            if fast_yaw_auto_enabled and args.fast_yaw_hypothesis == "auto":
                trial_args = copy.copy(args)
                trial_args.candidate_fallback = False
            print(f"[plan] yaw hypothesis={hypothesis_name}; "
                  f"candidate fallback={bool(getattr(trial_args, 'candidate_fallback', True))}",
                  flush=True)
            attempt_started = time.monotonic()
            try:
                row, diagnostics, _, attempt_elapsed = plan_library_grasp(
                    trial_args, arm, Pose, current, limits, hypothesis_predicted,
                    library, object_data, motion_velocity=motion_velocity,
                    observed_object_pose=hypothesis_observed)
                planning_elapsed += attempt_elapsed
                selected_hypothesis = hypothesis_name
                T_base_object = hypothesis_predicted
                observed_object_pose = hypothesis_observed
                if args.perception == "rgbd-fast":
                    evidence["fast_yaw_hypothesis"] = hypothesis_name
                break
            except RuntimeError as exc:
                planning_elapsed += time.monotonic() - attempt_started
                if first_plan_error is None:
                    first_plan_error = exc
                print(f"[plan] yaw hypothesis={hypothesis_name} failed: {exc}", flush=True)
                row = diagnostics = None
        else:
            # Preserve the full-pool fallback after both fast yaw probes fail,
            # but try the alternate branch first. In the common failure mode
            # the configured branch has a large relaxed pool while the
            # alternate branch has a small strict XY pool, so this ordering is
            # both faster and more likely to recover a reachable pose.
            if (fast_yaw_auto_enabled and args.fast_yaw_hypothesis == "auto"
                    and args.candidate_fallback):
                fallback_error = first_plan_error
                for hypothesis_name, hypothesis_predicted, hypothesis_observed in reversed(plan_attempts):
                    print(f"[plan] yaw shortlist failed; widening {hypothesis_name} pool",
                          flush=True)
                    fallback_started = time.monotonic()
                    try:
                        row, diagnostics, _, fallback_elapsed = plan_library_grasp(
                            args, arm, Pose, current, limits, hypothesis_predicted,
                            library, object_data, motion_velocity=motion_velocity,
                            observed_object_pose=hypothesis_observed)
                        planning_elapsed += fallback_elapsed
                        selected_hypothesis = hypothesis_name
                        T_base_object = hypothesis_predicted
                        observed_object_pose = hypothesis_observed
                        evidence["fast_yaw_hypothesis"] = hypothesis_name
                        break
                    except RuntimeError as exc:
                        planning_elapsed += time.monotonic() - fallback_started
                        fallback_error = exc
                        print(f"[plan] widened yaw hypothesis={hypothesis_name} failed: {exc}",
                              flush=True)
                else:
                    show_intercept_failure_preview(
                        plan_attempts[-1][1], plan_attempts[-1][2])
                    raise fallback_error
            else:
                show_intercept_failure_preview(
                    plan_attempts[-1][1], plan_attempts[-1][2])
                raise first_plan_error

        print("[timing] perception-to-plan:", json.dumps({
            "seconds": round(time.monotonic() - perception_started, 3),
            "ik_seconds": round(planning_elapsed, 3),
            "fast_yaw_hypothesis": selected_hypothesis,
        }, ensure_ascii=False), flush=True)

        (_, c, T_pre, T_grasp, T_lift, pre_target, grasp_target, lift_target,
         q_pre, q_grasp, q_lift, deltas, contact_time_s,
         contact_deadline_monotonic) = row
        # The selected row may have been translated to the estimated physical
        # arrival time. Use that final object pose for distance and preview
        # overlays instead of the initial fixed-horizon pose.
        planned_object_pose = object_pose_from_library_palm(T_grasp, c)
        center_metrics = palm_object_center_metrics(planned_object_pose, T_grasp, object_data)
        center_metrics.update({
            "candidate": c["candidate_id"],
            "center_definition": "midpoint of CAD bounds_object_m",
            "palm_frame": library.get("frames", {}).get("palm_frame"),
            "interpretation": "3D palm-origin to CAD-bounds-center distance; not surface clearance",
        })
        print("[distance] palm ↔ object center:",
              json.dumps(center_metrics, ensure_ascii=False), flush=True)
        print(
            "[pose] RGB-D 预览将显示 grasp_pipe.py 最终选中的 library palm pose；"
            "IK 目标已用官方 A7+O6 安装变换换算到 SDK TCP frame。",
            flush=True,
        )
        if contact_deadline_monotonic is not None:
            remaining_contact = max(0.0, contact_deadline_monotonic - time.monotonic())
            print("[intercept] 预计接触："
                  f"{contact_time_s:.2f} s（当前规划完成后剩余约 "
                  f"{remaining_contact:.2f} s）；到预抓取位后等待管道到达。",
                  flush=True)
        # Preview the actual collision mesh extent.  Projecting the eight
        # corners of object.json's axis-aligned bounds creates a much larger
        # rectangle around the elbow because those corners are mostly empty
        # space. geometry() is cached, so this does not add repeated latency.
        _, object_vertices, _ = geometry()
        cad_bbox = planner.project_model_bbox(
            object_vertices, planned_object_pose, T_base_camera, K, rgb.shape)
        if preview_required:
            confirmed = planner.show_palm_pose(
                T_base_camera, T_grasp, c["candidate_id"],
                evidence.get("component_bbox_xywh"), cad_bbox,
                args.camera_name, args.camera_frame, args.camera_timeout,
                require_enter=True,
            )
            if not confirmed:
                raise RuntimeError(
                    "操作者取消抓取；未执行预抓取、抓取或手部动作；"
                    "机械臂可能已停在记录姿态"
                )
        else:
            print("[preview] interactive palm-pose window disabled; use --show-palm-preview "
                  "or an RGB-D perception mode to enable", flush=True)
        stage_specs = [
            ("current_to_pregrasp", current, q_pre),
            ("pregrasp_to_grasp", q_pre, q_grasp),
            ("grasp_to_lift", q_grasp, q_lift),
        ]
        stage_joint_delta = {}
        for stage_name, q_from, q_to in stage_specs:
            per_joint = [abs(float(b) - float(a)) for a, b in zip(q_from, q_to)]
            limiting_joint = int(np.argmax(per_joint))
            stage_joint_delta[stage_name] = {
                "max_rad": per_joint[limiting_joint],
                "max_deg": math.degrees(per_joint[limiting_joint]),
                "limiting_joint_1based": limiting_joint + 1,
                "per_joint_abs_rad": per_joint,
            }
        print("[plan] chosen:", json.dumps({"candidate":c["candidate_id"],
              "mode":c["grasp_mode"],"mouth":c["mouth_id"],
              "intercept_contact_time_s": (contact_time_s
                                             if contact_deadline_monotonic is not None
                                             else None),
              "palm_poses_zyx":{"pregrasp":planner.pose_matrix_to_zyx(T_pre),
                                "grasp":planner.pose_matrix_to_zyx(T_grasp),
                                "lift":planner.pose_matrix_to_zyx(T_lift)},
              "sdk_tcp_targets_zyx":{"pregrasp":[pre_target.x,pre_target.y,pre_target.z,pre_target.rx,pre_target.ry,pre_target.rz],
                                      "grasp":[grasp_target.x,grasp_target.y,grasp_target.z,grasp_target.rx,grasp_target.ry,grasp_target.rz],
                                      "lift":[lift_target.x,lift_target.y,lift_target.z,lift_target.rx,lift_target.ry,lift_target.rz]},
              "stage_joint_delta":stage_joint_delta,
              "per_stage_delta_limit_rad":args.max_joint_delta,
              "motion_step_limit_rad":args.max_joint_delta,
              "fit_rms_mm": (fit["surface_rms_m"] * 1000
                             if args.perception == "rgbd-cad" else None)},
              ensure_ascii=False), flush=True)
        stage_paths = {
            "current_to_pregrasp": split_joint_path(current, q_pre, args.max_joint_delta),
            "pregrasp_to_grasp": split_joint_path(q_pre, q_grasp, args.max_joint_delta),
            "grasp_to_lift": split_joint_path(q_grasp, q_lift, args.max_joint_delta),
        }
        attempt.set_plan({
            "candidate": c["candidate_id"],
            "side": args.side,
            "object_pose": np.asarray(T_grasp).tolist(),
            "targets": {
                "pregrasp": [pre_target.x, pre_target.y, pre_target.z,
                             pre_target.rx, pre_target.ry, pre_target.rz],
                "grasp": [grasp_target.x, grasp_target.y, grasp_target.z,
                          grasp_target.rx, grasp_target.ry, grasp_target.rz],
                "lift": [lift_target.x, lift_target.y, lift_target.z,
                         lift_target.rx, lift_target.ry, lift_target.rz],
            },
            "routes": {
                name: [np.asarray(point, dtype=float).tolist() for point in path]
                for name, path in stage_paths.items()
            },
            "hand_close_percent": list(args.hand_close_percent),
            "execute": bool(args.execute),
        })
        segment_summary = {
            name: {"segments": len(path),
                   "step_limit_rad": args.max_joint_delta,
                   "total_max_joint_delta_rad": stage_joint_delta[name]["max_rad"]}
            for name, path in stage_paths.items()
        }
        print("[plan] 分段路点：" + json.dumps(segment_summary, ensure_ascii=False), flush=True)
        print("[SAFETY] IK 不含碰撞检测；运动路径和夹爪/环境间隙必须由现场人员监视。",flush=True)
        print(f"[hand] 到达 grasp 后自动闭合 O6，target={args.hand_close_percent}%, speed raw={args.hand_speed}", flush=True)
        if not args.execute:
            print("[dry-run] 未使能、未运动、未控制手。",flush=True)
            attempt_outcome = "dry_run"
            return 0
        print("[confirm] 已在 RGB palm pose 预览中按 Enter；开始前往预抓取位。", flush=True)

        def verify_endpoint(label, target, *, position_tolerance=None,
                            rotation_tolerance=None):
            position_tolerance = (args.position_tolerance
                                  if position_tolerance is None
                                  else position_tolerance)
            rotation_tolerance = (args.rotation_tolerance
                                  if rotation_tolerance is None
                                  else rotation_tolerance)
            grace_s = float(args.endpoint_error_grace_time)
            deadline = time.monotonic() + grace_s
            last_report = 0.0
            best = (float("inf"), float("inf"))
            while True:
                actual = arm.get_pose()
                attempt.arm_feedback(
                    [actual.x, actual.y, actual.z, actual.rx, actual.ry, actual.rz],
                    label=label, side=args.side, pose=True,
                )
                pe, re = goto._pose_errors(target, actual)
                best = min(best, (pe, re), key=lambda pair: pair[0] + 0.02 * pair[1])
                print_now = (last_report == 0.0
                             or time.monotonic() - last_report >= 0.5
                             or pe <= position_tolerance and re <= rotation_tolerance)
                if print_now:
                    print(f"[move] {label} endpoint feedback error: "
                          f"{pe*1000:.1f} mm / {re:.3f} rad "
                          f"(limit {position_tolerance*1000:.1f} mm / "
                          f"{rotation_tolerance:.3f} rad)", flush=True)
                    last_report = time.monotonic()
                if pe <= position_tolerance and re <= rotation_tolerance:
                    if grace_s > 0.0 and time.monotonic() + 1e-9 < deadline:
                        print(f"[move] {label}: 反馈已回到阈值内，继续后续动作", flush=True)
                    return
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise RuntimeError(
                        f"{label}: 到位误差超限，停止后续动作；"
                        f"grace={grace_s:.1f}s，最佳={best[0]*1000:.1f} mm / "
                        f"{best[1]:.3f} rad")
                if last_report == 0.0 or time.monotonic() - last_report < 0.1:
                    print(f"[move] {label}: 误差暂时超限，保持使能等待反馈稳定 "
                          f"({remaining:.1f}s)", flush=True)
                time.sleep(min(0.1, remaining))

        def move_segmented(label, waypoints, final_target=None):
            print(f"[move] {label}: {len(waypoints)} 个关节分段", flush=True)
            attempt.stage(label, side=args.side)
            for idx, q_waypoint in enumerate(waypoints, start=1):
                try:
                    attempt.arm_command(q_waypoint, label=f"{label}:{idx}", side=args.side)
                    arm.move_j(q_waypoint)
                except Exception:
                    try: arm.emergency_stop()
                    except Exception: pass
                    raise
                wait_until_settled(arm, args.settle_timeout)
                measured = list(arm.get_angles())
                attempt.arm_feedback(measured, label=f"{label}:{idx}", side=args.side)
                err = max(abs(float(a)-float(b)) for a,b in zip(measured, q_waypoint))
                print(f"[move] {label} segment {idx}/{len(waypoints)} joint feedback max error: {err:.4f} rad", flush=True)
                if err > args.joint_tolerance:
                    raise RuntimeError(f"{label} 第 {idx} 段：关节到位误差超限，停止后续动作")
            if final_target is not None:
                verify_endpoint(label, final_target)

        def move_linear(label, target):
            """Move continuously in Cartesian space for approach/lift stages."""
            start_angles = list(arm.get_angles())
            start_pose = arm.get_pose()
            attempt.stage(label, side=args.side)
            attempt.arm_feedback(start_angles, label=f"{label}:start", side=args.side)
            attempt.arm_feedback(
                [start_pose.x, start_pose.y, start_pose.z,
                 start_pose.rx, start_pose.ry, start_pose.rz],
                label=f"{label}:start", side=args.side, pose=True,
            )
            print(f"[move] {label}: Cartesian MoveL；"
                  f"v={args.approach_linear_velocity:.3f} m/s；"
                  f"a={args.approach_acceleration:.3f} m/s²；"
                  f"ω={args.approach_angular_velocity:.3f} rad/s",
                  flush=True)
            try:
                attempt.arm_command(
                    [target.x, target.y, target.z, target.rx, target.ry, target.rz],
                    label=label, side=args.side, pose=True,
                )
                arm.move_l(
                    target,
                    max_velocity=args.approach_linear_velocity,
                    max_angular_velocity=args.approach_angular_velocity,
                    acceleration=args.approach_acceleration,
                    angular_acceleration=args.approach_angular_acceleration,
                    current_pose=start_pose,
                    current_angles=start_angles,
                )
            except Exception:
                try: arm.emergency_stop()
                except Exception: pass
                raise
            wait_until_settled(arm, args.settle_timeout)
            verify_endpoint(
                label,
                target,
                position_tolerance=args.approach_position_tolerance,
                rotation_tolerance=args.approach_rotation_tolerance,
            )

        def wait_for_intercept_approach():
            """Hold at pregrasp until the moving pipe reaches the approach time."""
            if contact_deadline_monotonic is None:
                return
            approach_seconds = estimate_cartesian_motion_seconds(
                T_pre, T_grasp, args.approach_linear_velocity,
                args.approach_angular_velocity)
            wait_s = interception_wait_seconds(
                contact_deadline_monotonic, approach_seconds,
                safety_margin=args.intercept_safety_margin)
            remaining = contact_deadline_monotonic - time.monotonic()
            if wait_s > 0.0:
                print("[intercept] 已到预抓取位；"
                      f"接近段预计 {approach_seconds:.2f} s，"
                      f"等待 {wait_s:.2f} s 后开始 pregrasp→grasp。", flush=True)
                deadline = time.monotonic() + wait_s
                while True:
                    left = deadline - time.monotonic()
                    if left <= 0.0:
                        break
                    time.sleep(min(0.05, left))
            elif remaining < -float(args.intercept_late_tolerance):
                print("[intercept] 已超过预计接触时刻 "
                      f"{-remaining:.2f} s；立即执行接近，结果可能错过管道。",
                      flush=True)
            else:
                print("[intercept] 已到预抓取位；无需额外等待，立即执行接近。",
                      flush=True)

        move_segmented("current→pregrasp", stage_paths["current_to_pregrasp"], pre_target)
        wait_for_intercept_approach()
        move_linear("pregrasp→grasp", grasp_target)
        # From this point on the hand may have contacted the pipe. Keep the arm
        # enabled even if closure feedback or the operator check fails.
        holding_object = True
        reached_target = close_o6(
            hand, args.hand_close_percent, args.hand_speed, args.hand_timeout,
            attempt=attempt,
        )
        if reached_target:
            ask("闭合目标已到位。请确认管道确实被夹住、手指与传送带无干涉后，再确认抬升", decision="lift_after_close")
        else:
            ask("手指反馈在目标前停止；这不证明触发了保护或已抓稳。请检查物体夹持/间隙，确认可以安全抬升后再继续；否则 Ctrl-C", decision="lift_after_short_close")
        move_linear("grasp→vertical lift", lift_target)
        print("[done] 已抬升到目标高度并停在该位姿；机械臂保持使能以支撑负载。脚本不会自动继续或失能，请现场监护。",flush=True)
        while True:
            try:
                command = input("[hold] 机械臂继续保持当前位姿；仅在负载已被外部可靠支撑/取下后输入 release：").strip().lower()
            except EOFError as exc:
                raise RuntimeError("保持负载时需要保持交互终端运行；未收到 release，机器人仍保持使能") from exc
            if command == "release":
                ask("再次确认负载已由外部可靠支撑/取下；确认后将使能关闭", decision="release_load")
                holding_object = False
                attempt_outcome = "ok"
                return 0
            print("[hold] 未收到 release；继续保持当前位姿，不执行后续动作。", flush=True)
    except KeyboardInterrupt:
        attempt_outcome = "interrupted"
        if enabled and not locals().get("holding_object", False):
            try:
                arm.emergency_stop()
                runlog.event("safety.stop", level="warning", holding=False, result="sent")
            except Exception: pass
        elif enabled:
            runlog.event("safety.stop", level="warning", holding=True, result="not_sent")
            print("[SAFETY] 可能仍夹持/承载物体；未自动急停或失能，请立即现场接管。", flush=True)
        raise
    except Exception:
        if enabled and not locals().get("holding_object", False):
            try:
                arm.emergency_stop()
                runlog.event("safety.stop", level="warning", holding=False, result="sent")
            except Exception: pass
        elif enabled:
            runlog.event("safety.stop", level="warning", holding=True, result="not_sent")
            print("[SAFETY] 可能仍夹持/承载物体；未自动急停或失能，请立即现场接管。", flush=True)
        raise
    finally:
        # On Ctrl-C, terminal close (SIGHUP), or SIGTERM, recover to zero before
        # disabling only when no object may be held.  A hard kill (SIGKILL), power
        # loss, or process crash cannot be caught by Python.
        if abort_state["requested"] and args.abort_home:
            recover_abort_home(
                arm, args, enabled=enabled,
                holding_object=locals().get("holding_object", False))
        # Never automatically disable the arm while it may be carrying the pipe.
        if enabled and not locals().get("holding_object", False):
            try: arm.disable()
            except Exception: pass
        if not locals().get("holding_object", False):
            try: arm.close()
            except Exception: pass
            if hand is not None:
                try: hand.close()
                except Exception: pass
        else:
            print("[SAFETY] 当前可能仍持有负载：未自动失能/关闭控制通道；请现场接管。", flush=True)
        attempt.finish(
            attempt_outcome,
            holding_object=locals().get("holding_object", False),
            enabled=enabled,
        )
        for signum, handler in previous_handlers.items():
            try:
                signal.signal(signum, handler)
            except Exception:
                pass


def parse_args(argv=None):
    return grasp_cli.parse_args(argv, description=__doc__)


if __name__ == "__main__":
    with runlog.session("grasp_pipe", route="dynamic"):
        try:
            if not any(option in sys.argv[1:] for option in ("-h", "--help")):
                grasp_camera.prepare_environment()
            raise SystemExit(run(parse_args()))
        except KeyboardInterrupt: raise SystemExit("中断：已尝试软件急停")
        except Exception as exc:
            print(f"[grasp] ERROR: {exc}",file=sys.stderr,flush=True)
            raise SystemExit(1)
