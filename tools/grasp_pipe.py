#!/usr/bin/env python3
"""RGB-D DN110 grasp assistant for A7 + O6.

Dry-run by default. Hardware motion requires --execute and operator confirmation.
O6 closure uses an explicit real-hand angle target; MuJoCo hand targets are not used.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import plan_pipe_grasp as planner
import goto_pose as goto
import replay_drag_state as replay

# Measured on the installed head Gemini at 640x480.
DEFAULT_BELT_ROI_PX = (25, 265, 615, 445)
DEFAULT_BELT_IMAGE_SIZE = (640, 480)


def connect_o6(side, channel):
    try:
        from linkerbot_hand import HandDevice
        from linkerbot_transport.can import CANTransport
    except ImportError:
        sdk_root = Path.home() / "robot_stack" / "sources"
        for relative in ("linkerbot-hand-python-sdk/src", "linkerbot-transport/src"):
            candidate = sdk_root / relative
            if candidate.is_dir():
                sys.path.insert(0, str(candidate))
        try:
            from linkerbot_hand import HandDevice
            from linkerbot_transport.can import CANTransport
        except ImportError as exc:
            raise RuntimeError("找不到 linkerbot_hand/linkerbot_transport；无法控制 O6") from exc

    hand = HandDevice(model="O6", side=side, transport=CANTransport(channel))
    hand.open()
    info = hand.get_device_info(timeout=1.0)
    if info.model != "O6" or info.side.value != side:
        hand.close()
        raise RuntimeError(f"手部身份不匹配，期望 O6/{side}，实际 {info}")
    print(f"[hand] connected O6 {side}, serial={info.serial_number}, channel={channel}", flush=True)
    return hand


def close_o6(hand, target_percent, speed, timeout):
    """Send a close target; return whether target reached or motion settled short."""
    before = list(hand.get_angles(timeout=1.0).percent)
    print(f"[hand] close from {np.round(before, 1).tolist()} to {target_percent}%; speed raw={speed}", flush=True)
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


def ask(prompt: str) -> None:
    try:
        input(prompt + " [Enter 继续 / Ctrl-C 中止] ")
    except EOFError as exc:
        raise RuntimeError("需要交互式终端确认；未收到确认，停止") from exc


def wait_until_settled(arm, timeout: float) -> None:
    """Block until joint feedback is stationary; keep waiting instead of aborting."""
    attempts = 0
    while not goto._settle(arm, timeout):
        attempts += 1
        print(f"[settle] 反馈仍在变化，继续阻塞等待（累计 {attempts * timeout:.0f} s）", flush=True)


def get_pose_ik(arm, Pose, T, seed, limits):
    target = Pose.from_list(planner.pose_matrix_to_zyx(T))
    result = goto._solve_ik(arm, target, seed, seed, limits)
    return target, result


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


def palm_object_center_metrics(T_base_object, T_base_palm, object_data):
    """Return CAD-bounds center, palm origin, and their base-frame separation."""
    bounds = np.asarray(object_data["bounds_object_m"], dtype=float)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all():
        raise ValueError("object bounds_object_m must be a finite 2x3 array")
    center_object = bounds.mean(axis=0)
    center_base = T_base_object[:3, :3] @ center_object + T_base_object[:3, 3]
    palm_base = np.asarray(T_base_palm, dtype=float)[:3, 3]
    palm_minus_center = palm_base - center_base
    distance_m = float(np.linalg.norm(palm_minus_center))
    return {
        "object_center_base_m": center_base.tolist(),
        "palm_origin_base_m": palm_base.tolist(),
        "palm_minus_center_base_m": palm_minus_center.tolist(),
        "distance_m": distance_m,
        "distance_mm": distance_m * 1000.0,
    }


def run(args):
    if len(args.hand_close_percent) != 6 or any(not math.isfinite(v) or not 0 <= v <= 100 for v in args.hand_close_percent):
        raise ValueError("--hand-close-percent 必须是 6 个 0..100 之间的有限值")
    if not 1 <= args.hand_speed <= 255 or args.hand_timeout <= 0:
        raise ValueError("--hand-speed 必须在 1..255，--hand-timeout 必须为正")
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
    if library.get("object_id") != object_data.get("object_id"):
        raise RuntimeError("抓取库与物体几何 ID 不匹配")
    if library.get("frames", {}).get("palm_frame") != "lh_hand_base_link (wrist_mount origin)":
        raise RuntimeError("抓取库 palm frame 不匹配")

    try:
        from linkerbot_arm import A7, Pose
    except ImportError as exc:
        raise RuntimeError("请 source ROS 2 并使用 linkerbot-arm-jazzy venv") from exc
    arm = A7(side=args.side, interface_name=args.can,
             tcp_offset=list(args.tcp), world_frame="urdf")
    enabled = False
    holding_object = False
    stage_thread = None
    hand = None
    try:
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
            """Replay the CSV suffix from nearest sample to final state in a worker thread."""
            arm.set_velocities([args.velocity] * goto.NUM_JOINTS)
            arm.set_accelerations([args.acceleration] * goto.NUM_JOINTS)
            for idx, q_waypoint in enumerate(stage_waypoints, start=1):
                try:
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

        # IK is intentionally seeded from the recorded endpoint. In execute mode,
        # camera perception runs first, then staging and IK search overlap.
        current = recorded_final

        # Capture RGB-D before staging, then overlap staging with IK search.
        sys.path.insert(0, str(ROOT / "conveyor_grasp_bundle/scripts"))
        from conveyor_dn110 import fit_elbow, geometry
        capture_args = SimpleNamespace(camera_name=args.camera_name,
                                       camera_timeout=args.camera_timeout,
                                       camera_frame=args.camera_frame,
                                       support_z=None, belt_bounds=None)
        points, evidence, rgb, depth, K = planner.get_rgbd_observation(
            capture_args, T_base_camera,
            belt_roi_px=args.belt_roi or DEFAULT_BELT_ROI_PX,
            expected_image_size=DEFAULT_BELT_IMAGE_SIZE if args.belt_roi is None else None,
        )
        t_obj, R_obj, fit = fit_elbow(points, None, max_surface_rms=args.max_fit_rms_mm / 1000.)
        if fit["surface_rms_m"] > args.max_fit_rms_mm / 1000.:
            raise RuntimeError("CAD 拟合误差超过阈值，停止抓取")
        T_base_object = np.eye(4)
        T_base_object[:3, :3], T_base_object[:3, 3] = R_obj, t_obj
        print("[fit]", json.dumps({"rms_mm": fit["surface_rms_m"]*1000,
                                  "depth_points": fit.get("pixels"),
                                  "bbox": evidence.get("component_bbox_xywh")}, ensure_ascii=False), flush=True)

        stage_result = {"joints": None, "error": None}
        if args.execute:
            ask("确认左臂到记录最终状态的路径无障碍、工作区无人、急停可触达。开始低速移动；视觉已完成后将与 IK 搜索并行")
            arm.enable(); enabled = True

            def stage_worker():
                try:
                    stage_result["joints"] = stage_to_recorded_state()
                except BaseException as exc:
                    stage_result["error"] = exc

            stage_thread = threading.Thread(target=stage_worker, name="recorded-state-staging", daemon=False)
            stage_thread.start()
            print("[state] 正在分段前往 CSV 最终 state；并行搜索以该 state 为 seed 的 Palm IK。", flush=True)
        else:
            print("[dry-run] 不移动机械臂；IK 以 CSV 记录的最终关节状态作为 seed。", flush=True)

        print("[robot] IK seed joints:", np.round(current, 4).tolist(), flush=True)
        rec = set(library.get("recommended_candidate_ids", []))
        ordered_candidates = sorted(library["candidates"], key=lambda c: (
            c["candidate_id"] not in rec,
            not c.get("yaw_validation", {}).get("all_passed", False),
            -int(c.get("yaw_validation", {}).get("passed", 0))))
        cand = (ordered_candidates[:args.candidate_limit]
                if args.candidate_limit > 0 else ordered_candidates)
        print(f"[plan] searching {len(cand)}/{len(library['candidates'])} grasp-library candidates", flush=True)
        ranked = []
        diagnostics = {"tested": 0, "pregrasp_ik_fail": 0, "grasp_ik_fail": 0,
                       "lift_ik_fail": 0, "over_joint_delta": 0}
        for c, T_palm, outward in planner.library_poses(T_base_object,
                {**library, "candidates": cand}, object_data):
            diagnostics["tested"] += 1
            if diagnostics["tested"] % 50 == 0:
                print(f"[plan] IK search progress: {diagnostics['tested']}/{len(cand)}", flush=True)
            T_pre = T_palm.copy()
            T_pre[:3, 3] += args.pregrasp_distance * outward
            T_lift = T_palm.copy()
            T_lift[:3, 3] += np.array([0., 0., args.lift_height])
            T_pre_tcp = planner.palm_to_sdk_tcp_pose(T_pre, args.side, args.tcp)
            T_grasp_tcp = planner.palm_to_sdk_tcp_pose(T_palm, args.side, args.tcp)
            T_lift_tcp = planner.palm_to_sdk_tcp_pose(T_lift, args.side, args.tcp)
            pre_target, pre_ik = get_pose_ik(arm, Pose, T_pre_tcp, current, limits)
            if pre_ik is None:
                diagnostics["pregrasp_ik_fail"] += 1
                continue
            _, q_pre, pre_pe, pre_re, _ = pre_ik
            grasp_target, grasp_ik = get_pose_ik(arm, Pose, T_grasp_tcp, q_pre, limits)
            if grasp_ik is None:
                diagnostics["grasp_ik_fail"] += 1
                continue
            _, q_grasp, grasp_pe, grasp_re, _ = grasp_ik
            lift_target, lift_ik = get_pose_ik(arm, Pose, T_lift_tcp, q_grasp, limits)
            if lift_ik is None:
                diagnostics["lift_ik_fail"] += 1
                continue
            _, q_lift, lift_pe, lift_re, _ = lift_ik
            deltas = [max(abs(a-b) for a,b in zip(current,q_pre)),
                      max(abs(a-b) for a,b in zip(q_pre,q_grasp)),
                      max(abs(a-b) for a,b in zip(q_grasp,q_lift))]
            if max(deltas) > args.max_joint_delta:
                diagnostics["over_joint_delta"] += 1
            # Keep every continuously IK-reachable candidate for ranking. The
            # motion threshold is an execution gate, not an IK-feasibility test.
            score = sum(deltas)
            ranked.append((score,c,T_pre,T_palm,T_lift,pre_target,grasp_target,lift_target,
                           q_pre,q_grasp,q_lift,deltas))
        if stage_thread is not None:
            stage_thread.join()
            if stage_result["error"] is not None:
                raise RuntimeError(f"并行前往记录最终 state 失败：{stage_result['error']}") from stage_result["error"]
            current = list(stage_result["joints"])
            print("[state] IK 搜索期间已到达 CSV 最终 state；使用实测终态确认后继续。", flush=True)
        if not ranked:
            print("[plan] IK diagnostics:", json.dumps(diagnostics, ensure_ascii=False), flush=True)
            raise RuntimeError("搜索过的 library 候选均未通过 pregrasp→grasp→lift 连续 IK；请检查目标位姿、臂侧、TCP、标定以及抓取库姿态")
        ranked.sort(key=lambda x:x[0])
        row=ranked[0]
        _,c,T_pre,T_grasp,T_lift,pre_target,grasp_target,lift_target,q_pre,q_grasp,q_lift,deltas=row
        center_metrics = palm_object_center_metrics(T_base_object, T_grasp, object_data)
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
        _, object_vertices, _ = geometry()
        cad_bbox = planner.project_model_bbox(
            object_vertices, T_base_object, T_base_camera, K, rgb.shape)
        planner.show_palm_pose(
            T_base_camera, T_grasp, c["candidate_id"],
            evidence.get("component_bbox_xywh"), cad_bbox,
            args.camera_name, args.camera_frame, args.camera_timeout)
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
              "palm_poses_zyx":{"pregrasp":planner.pose_matrix_to_zyx(T_pre),
                                "grasp":planner.pose_matrix_to_zyx(T_grasp),
                                "lift":planner.pose_matrix_to_zyx(T_lift)},
              "sdk_tcp_targets_zyx":{"pregrasp":[pre_target.x,pre_target.y,pre_target.z,pre_target.rx,pre_target.ry,pre_target.rz],
                                      "grasp":[grasp_target.x,grasp_target.y,grasp_target.z,grasp_target.rx,grasp_target.ry,grasp_target.rz],
                                      "lift":[lift_target.x,lift_target.y,lift_target.z,lift_target.rx,lift_target.ry,lift_target.rz]},
              "stage_joint_delta":stage_joint_delta,
              "per_stage_delta_limit_rad":args.max_joint_delta,
              "motion_step_limit_rad":args.max_joint_delta,
              "fit_rms_mm":fit["surface_rms_m"]*1000}, ensure_ascii=False),flush=True)
        stage_paths = {
            "current_to_pregrasp": split_joint_path(current, q_pre, args.max_joint_delta),
            "pregrasp_to_grasp": split_joint_path(q_pre, q_grasp, args.max_joint_delta),
            "grasp_to_lift": split_joint_path(q_grasp, q_lift, args.max_joint_delta),
        }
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
            return 0
        ask("确认工作区无人、管道与传送带静止、O6 已张开且急停可触达。开始前往预抓取位")

        def move_segmented(label, waypoints, final_target=None):
            print(f"[move] {label}: {len(waypoints)} 个关节分段", flush=True)
            for idx, q_waypoint in enumerate(waypoints, start=1):
                try:
                    arm.move_j(q_waypoint)
                except Exception:
                    try: arm.emergency_stop()
                    except Exception: pass
                    raise
                wait_until_settled(arm, args.settle_timeout)
                measured = list(arm.get_angles())
                err = max(abs(float(a)-float(b)) for a,b in zip(measured, q_waypoint))
                print(f"[move] {label} segment {idx}/{len(waypoints)} joint feedback max error: {err:.4f} rad", flush=True)
                if err > args.joint_tolerance:
                    raise RuntimeError(f"{label} 第 {idx} 段：关节到位误差超限，停止后续动作")
            if final_target is not None:
                actual=arm.get_pose()
                pe,re=goto._pose_errors(final_target,actual)
                print(f"[move] {label} endpoint feedback error: {pe*1000:.1f} mm / {re:.3f} rad",flush=True)
                if pe>args.position_tolerance or re>args.rotation_tolerance:
                    raise RuntimeError(f"{label}: 到位误差超限，停止后续动作")

        move_segmented("current→pregrasp", stage_paths["current_to_pregrasp"], pre_target)
        move_segmented("pregrasp→grasp", stage_paths["pregrasp_to_grasp"], grasp_target)
        # From this point on the hand may have contacted the pipe. Keep the arm
        # enabled even if closure feedback or the operator check fails.
        holding_object = True
        reached_target = close_o6(hand, args.hand_close_percent, args.hand_speed, args.hand_timeout)
        if reached_target:
            ask("闭合目标已到位。请确认管道确实被夹住、手指与传送带无干涉后，再确认抬升")
        else:
            ask("手指反馈在目标前停止；这不证明触发了保护或已抓稳。请检查物体夹持/间隙，确认可以安全抬升后再继续；否则 Ctrl-C")
        move_segmented("grasp→vertical lift", stage_paths["grasp_to_lift"], lift_target)
        print("[done] 已抬升到目标高度并停在该位姿；机械臂保持使能以支撑负载。脚本不会自动继续或失能，请现场监护。",flush=True)
        while True:
            try:
                command = input("[hold] 机械臂继续保持当前位姿；仅在负载已被外部可靠支撑/取下后输入 release：").strip().lower()
            except EOFError as exc:
                raise RuntimeError("保持负载时需要保持交互终端运行；未收到 release，机器人仍保持使能") from exc
            if command == "release":
                ask("再次确认负载已由外部可靠支撑/取下；确认后将使能关闭")
                holding_object = False
                return 0
            print("[hold] 未收到 release；继续保持当前位姿，不执行后续动作。", flush=True)
    except KeyboardInterrupt:
        if enabled and not locals().get("holding_object", False):
            try: arm.emergency_stop()
            except Exception: pass
        elif enabled:
            print("[SAFETY] 可能仍夹持/承载物体；未自动急停或失能，请立即现场接管。", flush=True)
        raise
    except Exception:
        if enabled and not locals().get("holding_object", False):
            try: arm.emergency_stop()
            except Exception: pass
        elif enabled:
            print("[SAFETY] 可能仍夹持/承载物体；未自动急停或失能，请立即现场接管。", flush=True)
        raise
    finally:
        # Do not close the SDK while the staging worker might still be using it.
        if stage_thread is not None and stage_thread.is_alive():
            if enabled:
                try: arm.emergency_stop()
                except Exception: pass
            stage_thread.join()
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


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute",action="store_true",help="允许真机执行；默认 dry-run")
    p.add_argument("--camera-name",default="gemini")
    p.add_argument("--camera-frame",default="gemini_color_optical_frame")
    p.add_argument("--camera-timeout",type=float,default=10.)
    p.add_argument("--belt-roi", nargs=4, type=int, metavar=("X_MIN", "Y_MIN", "X_MAX", "Y_MAX"),
                   help="Belt ROI in RGB pixels, upper bounds excluded "
                        f"(640x480 default: {DEFAULT_BELT_ROI_PX})")
    p.add_argument("--start-state-csv",type=Path,default=None,
                   help="手动拖拽记录 CSV；默认使用 Log/ 中最新 left_arm_drag_state_*.csv")
    p.add_argument("--simplify-tolerance",type=float,default=.015,
                   help="CSV 回放轨迹简化容差，与 replay_drag_state.py 一致 (rad)")
    p.add_argument("--max-start-delta",type=float,default=.6,
                   help="当前姿态接入 CSV 最近采样点的最大关节差，与 replay_drag_state.py 一致 (rad)")
    p.add_argument("--calibration",type=Path,default=planner.DEFAULT_CALIBRATION)
    p.add_argument("--library",type=Path,default=planner.DEFAULT_LIBRARY)
    p.add_argument("--object",type=Path,default=planner.DEFAULT_OBJECT)
    p.add_argument("--can",default="can1")
    p.add_argument("--side",choices=("left","right"),default="left")
    p.add_argument("--hand-can",default="can2",help="O6 CAN 接口；已检测到左手 O6 在 can2")
    p.add_argument("--hand-close-percent",nargs=6,type=float,
                   default=[40.,7.,0.,0.,0.,0.],
                   metavar=("THUMB_FLEX","THUMB_ABD","INDEX","MIDDLE","RING","PINKY"),
                   help="O6 calibrated target percentages (default is official fist preset conversion)")
    p.add_argument("--hand-speed",type=int,default=5,
                   help="O6 raw speed count, explicitly configured before closing")
    p.add_argument("--hand-timeout",type=float,default=60.,
                   help="seconds to wait for O6 target feedback; timeout blocks lift")
    p.add_argument("--tcp",nargs=3,type=float,default=[0.,0.,0.],
                   metavar=("DX", "DY", "DZ"),
                   help="额外 SDK TCP 平移（米），相对 A7 最后一个 URDF link；默认零。library palm 安装变换会自动补偿")
    p.add_argument("--candidate-limit",type=int,default=0,
                   help="最多搜索多少个库候选；0 表示搜索整个库（默认）")
    p.add_argument("--pregrasp-distance",type=float,default=.08)
    p.add_argument("--lift-height",type=float,default=.04,
                   help="抓取后沿 base Z 抬升高度 (m，默认 0.04；dry-run 请先确认 IK)")
    p.add_argument("--max-fit-rms-mm",type=float,default=3.5)
    p.add_argument("--max-joint-delta",type=float,default=.20)
    p.add_argument("--velocity",type=float,default=.08)
    p.add_argument("--acceleration",type=float,default=1.)
    p.add_argument("--settle-timeout",type=float,default=4.)
    p.add_argument("--position-tolerance",type=float,default=.004)
    p.add_argument("--rotation-tolerance",type=float,default=.04)
    p.add_argument("--joint-tolerance",type=float,default=.04,help="每个关节分段到位误差上限 (rad)")
    args = p.parse_args(argv)
    if args.belt_roi is not None:
        left, top, right, bottom = args.belt_roi
        if not (0 <= left < right and 0 <= top < bottom):
            p.error("--belt-roi requires 0 <= X_MIN < X_MAX and 0 <= Y_MIN < Y_MAX")
    # Match replay_drag_state's conservative operating envelope and reject bad
    # motion parameters before connecting to RGB-D/robot or starting IK work.
    if not 0.0 < args.velocity <= 0.3:
        p.error("--velocity 必须在 (0, 0.3] rad/s 内")
    if not 1.0 <= args.acceleration <= 2.0:
        p.error("--acceleration 必须在 [1, 2] rad/s² 内（A7 SDK 最小值为 1.0）")
    if not 0.0 < args.max_joint_delta <= 0.2:
        p.error("--max-joint-delta 必须在 (0, 0.2] rad 内")
    if not 0.0 <= args.simplify_tolerance <= 0.05:
        p.error("--simplify-tolerance 必须在 [0, 0.05] rad 内")
    if not 0.0 < args.max_start_delta <= 0.8:
        p.error("--max-start-delta 必须在 (0, 0.8] rad 内")
    return args


if __name__=="__main__":
    try: raise SystemExit(run(parse_args()))
    except KeyboardInterrupt: raise SystemExit("中断：已尝试软件急停")
    except Exception as exc:
        print(f"[grasp] ERROR: {exc}",file=sys.stderr,flush=True)
        raise SystemExit(1)
