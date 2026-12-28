#!/usr/bin/env python3
"""Manual-drag eye-to-hand calibration for A7 + a fixed Orbbec RGB-D camera.

The arm is only read through CAN feedback; this program never enables, disables,
changes modes, or sends motion. Put the robot into its approved backdrive/teach
mode yourself. The script records paired robot FK and ChArUco (default) or AprilTag PnP samples at
stable poses, automatically by default or on a keypress with --manual-capture.
It solves and saves after the requested count.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

# Direct invocation also needs the shared tools (runlog, SDK and camera).
TOOLS = str(Path(__file__).resolve().parents[1])
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import numpy as np

import runlog
from calibration import DATA_DIR

from calibration import calibrate_eye_to_hand as calibration  # noqa: E402
from calibration import charuco_board
from calibration import calibration_stillness as stillness


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--serial", required=True, help="Orbbec serial number")
    charuco_board.add_options(p)
    stillness.add_arguments(p)
    p.add_argument("--tag-size", type=float, help="AprilTag black-square edge, meters")
    p.add_argument("--tag-id", type=int)
    p.add_argument("--camera-name", default="gemini")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--no-rgb-denoise", action="store_true",
                   help="Use raw RGB for target detection and preview")
    p.add_argument("--no-launch-driver", action="store_true", help="Use an already-running /gemini camera node")
    p.add_argument("--can", default="can_left_arm")
    p.add_argument("--side", choices=("left", "right"), default="left")
    p.add_argument("--tcp", nargs=3, type=float, default=(0.0, 0.0, 0.0), metavar=("DX", "DY", "DZ"),
                   help="Same tool/TCP offset used by A7 FK, meters")
    p.add_argument("--samples", type=int, help="Stable poses (default 40 for ChArUco, 12 for AprilTag)")
    p.add_argument("--manual-capture", action="store_true",
                   help="Trigger each sample with Space or Enter in the RGB-D window")
    p.add_argument("--min-pose-joint-delta", type=float, default=0.10, help="Minimum max-joint change from previous sample to arm the next sample, rad")
    p.add_argument("--frames-per-sample", type=int, default=15)
    p.add_argument("--capture-timeout", type=float, default=8.0,
                   help="Seconds to wait for a valid sample after a manual trigger")
    p.add_argument("--max-reprojection-error", type=float, default=2.5)
    p.add_argument("--ambiguity-gap-px", type=float, default=0.08, help="Reject PnP if two distinct poses differ by less than this reprojection gap")
    p.add_argument("--ambiguity-rotation-deg", type=float, default=8.0, help="Consider PnP solutions distinct above this rotation difference")
    p.add_argument("--output-dir", type=Path,
                   help="Separate output directory; does not overwrite earlier manual or active calibrations")
    args = p.parse_args(argv)
    charuco_board.configure(p, args, manual=True)
    stillness.validate(p, args)
    if args.samples is None:
        args.samples = 40 if args.target == "charuco" else 12
    if args.samples < 3:
        p.error("手眼求解至少需要 3 个位姿")
    if args.output_dir is None:
        args.output_dir = DATA_DIR / "manual_ambiguity_checked"
    if not args.serial.strip() or (args.target == "apriltag" and (
            args.tag_size is None or not math.isfinite(args.tag_size) or args.tag_size <= 0 or args.tag_id < 0)):
        p.error("serial/tag-size/tag-id 参数无效")
    if not math.isfinite(args.max_reprojection_error) or args.max_reprojection_error <= 0:
        p.error("max-reprojection-error 必须为有限正数")
    if min(args.width, args.height, args.fps, args.samples, args.frames_per_sample) <= 0:
        p.error("分辨率、FPS、样本数和采样帧数必须为正")
    if (not all(math.isfinite(x) for x in (args.capture_timeout, args.min_pose_joint_delta,
                                             args.ambiguity_gap_px, args.ambiguity_rotation_deg))
            or args.capture_timeout <= 0 or args.min_pose_joint_delta <= 0
            or args.ambiguity_gap_px < 0 or args.ambiguity_rotation_deg < 0):
        p.error("采样超时和反馈阈值必须为正")
    return args


def run(args):
    try:
        import cv2
        from workspace_sdk import use_sdk
        use_sdk("arm")
        from linkerbot_arm import A7
    except ImportError as exc:
        raise RuntimeError("缺少 OpenCV / linkerbot_arm；请 source ROS 2 与 Orbbec 环境并使用 linkerbot-arm-jazzy venv") from exc
    detect_fn = calibration.make_target_detector(cv2, args)
    camera = arm = None
    samples = []
    window = stillness.Window(args)
    stable_q = []
    stable_transforms, stable_errors, stable_metadata = [], [], []
    stable_last_rgb = None
    last_valid_time = None
    waiting_for_new_pose = False
    last_sample_q = None
    capture_deadline = None
    preview_shown = False
    try:
        camera = calibration.OrbbecCamera(args)
        from can_identity import resolve_arm
        can = resolve_arm(args.can, args.side)
        arm = A7(side=args.side, interface_name=can, tcp_offset=list(args.tcp), world_frame="urdf")
        fb = arm.get_feedback()
        if not fb.is_fresh(args.max_feedback_age):
            raise RuntimeError("机器人反馈不新鲜；检查 CAN 和是否有其他进程占用")
        print(f"[robot] read-only feedback connected: {args.side} / {can}", flush=True)
        print("[safety] 只读采集：不会使能/失能、切换拖拽模式或发送运动指令。请先按机器人认可流程进入拖拽模式。", flush=True)
        if args.target == "charuco":
            print(f"[target] ChArUco {charuco_board.geometry(args.square_mm)}", flush=True)
        else:
            print(f"[tag] 要求 ID={args.tag_id}, 黑框边长={args.tag_size*1000:.1f} mm。Tag 必须刚性固定在末端。", flush=True)
        if args.manual_capture:
            print(f"[manual] 摆好并托稳机械臂，在 RGB-D 窗口按空格或 Enter 触发一组。请保持姿态直到记录成功或 {args.capture_timeout:g}s 超时。", flush=True)
        print(f"[capture] 关节跨度阈值 {args.max_joint_spread:.3f} rad。FK 跨度 {args.max_fk_mm} mm / {args.max_fk_deg}°，连续稳定 {args.stable_seconds}s，漏检期间仍检查反馈，累计 {args.frames_per_sample} 个有效且无歧义的 PnP 帧后记录。", flush=True)
        print(f"[PnP] 若两个不同姿态解的误差差值 < {args.ambiguity_gap_px:.2f}px 且旋转差 > {args.ambiguity_rotation_deg:.1f}°，该帧会被拒绝并在预览中提示。", flush=True)
        print(f"[capture] 需采集 {args.samples} 组，每组相对上一组至少变化 {args.min_pose_joint_delta:.2f} rad（最大单关节差）。完成后自动求解，可用 q、Esc 或 Ctrl-C 中止。", flush=True)
        print(f"[output] 暂存目录 {args.output_dir.resolve()}", flush=True)

        while len(samples) < args.samples:
            try:
                rgb, depth, K, D, metadata = camera.next_frame(0.2 if args.manual_capture else 2.0)
            except TimeoutError:
                window.clear()
                stable_q.clear(); stable_transforms.clear(); stable_errors.clear(); stable_metadata.clear()
                if preview_shown and (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    return 0
                if capture_deadline is not None and time.monotonic() >= capture_deadline:
                    capture_deadline = None
                    print("[manual] 等待 RGB-D 超时，请重新触发采集。", flush=True)
                continue
            processed_rgb = calibration.preprocess_rgb(cv2, rgb, denoise=not args.no_rgb_denoise)
            observation = {}
            detection, ambiguity_status = calibration.detect_target(
                cv2, detect_fn, processed_rgb, K, D, args, args.tag_id, manual=True,
                observation=observation)
            feedback = arm.get_feedback()
            now = time.monotonic()
            status = ambiguity_status or (
                f"AprilTag ID={args.tag_id} not detected" if detection is None else None
            )
            valid_feedback = feedback.is_fresh(args.max_feedback_age)
            if valid_feedback:
                q = np.asarray([j.angle for j in feedback.joints], dtype=np.float64)
            else:
                q = None

            if q is not None and (q.shape != (7,) or not np.isfinite(q).all()):
                valid_feedback = False
                q = None
            if capture_deadline is not None and now >= capture_deadline:
                capture_deadline = None
                print("[manual] 采集超时，请托稳机械臂、调整标定板后重新按键。", flush=True)

            if waiting_for_new_pose and not args.manual_capture:
                moved = q is not None and last_sample_q is not None and float(np.max(np.abs(q-last_sample_q))) >= args.min_pose_joint_delta
                if moved:
                    waiting_for_new_pose = False
                    window.clear()
                    stable_q.clear(); stable_transforms.clear(); stable_errors.clear(); stable_metadata.clear()
                    print("[auto] 新姿态变化足够，等待静稳并自动采样…", flush=True)
                else:
                    status = f"Move arm to a new pose ({len(samples)}/{args.samples})"

            collecting = capture_deadline is not None if args.manual_capture else not waiting_for_new_pose
            if collecting:
                if not valid_feedback:
                    window.clear()
                    stable_q.clear(); stable_transforms.clear(); stable_errors.clear(); stable_metadata.clear()
                    status = "Robot feedback stale"
                else:
                    if stable_q and now - last_valid_time > args.max_feedback_age:
                        window.clear()
                        stable_q.clear(); stable_transforms.clear(); stable_errors.clear(); stable_metadata.clear()
                    if detection is not None or stable_q:
                        T = calibration.pose_to_matrix(arm.forward_kinematics(q))
                        reset = window.push(now, q, T)
                        if reset:
                            stable_q.clear(); stable_transforms.clear(); stable_errors.clear(); stable_metadata.clear()
                            if detection is None:
                                window.clear()
                            print(f"[stillness] reset: {reset}", flush=True)
                    if detection is not None:
                        last_valid_time = now
                        stable_q.append(q)
                        _mid, T_camera_tag, reproj, _corners = detection
                        stable_transforms.append(T_camera_tag)
                        stable_errors.append(reproj)
                        stable_metadata.append((metadata, observation))
                        stable_last_rgb = rgb
                    elapsed = window.elapsed
                    if ambiguity_status:
                        status = f"{ambiguity_status}; accepted {len(stable_transforms)}/{args.frames_per_sample}"
                    else:
                        status = f"Joint-stable {elapsed:.2f}s; Target frames {len(stable_transforms)}/{args.frames_per_sample}"
                    if (elapsed >= args.stable_seconds
                            and len(stable_transforms) >= args.frames_per_sample
                            and detection is not None):
                        q_mean = np.mean(np.stack(stable_q), axis=0)
                        if (last_sample_q is not None
                                and np.max(np.abs(q_mean - last_sample_q)) < args.min_pose_joint_delta):
                            capture_deadline = None
                            waiting_for_new_pose = True
                            print("[capture] 与上一组姿态太接近，请换一个姿态。", flush=True)
                            continue
                        pose = arm.forward_kinematics(q_mean)
                        index = len(samples) + 1
                        sample = {
                            "label": f"manual_{index:02d}",
                            "T_base_ee": calibration.pose_to_matrix(pose),
                            "T_camera_tag": calibration.average_transforms(stable_transforms),
                            "reprojection_error_px_median": float(np.median(stable_errors)),
                            "reprojection_error_px_mean": float(np.mean(stable_errors)),
                            "frames_used": len(stable_transforms),
                            "rgb": stable_last_rgb,
                            "camera_metadata": stable_metadata[-1][0],
                            "joint_angles_rad": q_mean.tolist(),
                            "stillness": window.stats(),
                        }
                        if args.target == "charuco":
                            sample["charuco_frames"] = [
                                dict(obs, timestamp_ms=meta.get("timestamp_ms"), joint_angles_rad=joints.tolist())
                                for (meta, obs), joints in zip(stable_metadata, stable_q)
                            ]
                        samples.append(sample)
                        last_sample_q = q_mean.copy()
                        waiting_for_new_pose = True
                        capture_deadline = None
                        window.clear()
                        stable_q.clear(); stable_transforms.clear(); stable_errors.clear(); stable_metadata.clear()
                        action = "manually recorded" if args.manual_capture else "auto-saved"
                        print(f"[sample] {index}/{args.samples} {action} | TCP=({pose.x:.3f}, {pose.y:.3f}, {pose.z:.3f}) m | PnP median={sample['reprojection_error_px_median']:.2f}px", flush=True)
                        if len(samples) < args.samples:
                            status = f"Recorded {len(samples)}/{args.samples}; move to next pose"
                        else:
                            break

            frame_count = len(stable_transforms)
            if args.manual_capture:
                if capture_deadline is None:
                    prompt = "Space/Enter to capture"
                    frame_count = 0
                else:
                    prompt = "Capturing - hold still"
                label = f"MANUAL {len(samples)}/{args.samples} | {prompt}"
            else:
                label = f"AUTO samples={len(samples)}/{args.samples}"
            preview = calibration.draw_rgbd_preview(
                cv2, processed_rgb, depth, detection, label, frame_count, args.frames_per_sample,
                detection_status=status,
            )
            cv2.imshow("Manual Eye-to-Hand Calibration | RGB-D", preview)
            preview_shown = True
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                return 0
            if args.manual_capture and not collecting and key in (ord(" "), 10, 13):
                if q is None:
                    print("[manual] 机器人反馈过期，请等待反馈恢复后再按键。", flush=True)
                elif last_sample_q is not None and np.max(np.abs(q - last_sample_q)) < args.min_pose_joint_delta:
                    print("[manual] 与上一组姿态太接近，请换一个姿态后再按键。", flush=True)
                else:
                    # A new trigger only accepts frames received after the keypress.
                    window.clear()
                    stable_q.clear(); stable_transforms.clear(); stable_errors.clear(); stable_metadata.clear()
                    stable_last_rgb = None
                    capture_deadline = time.monotonic() + args.capture_timeout
                    print(f"[manual] 正在采集第 {len(samples) + 1}/{args.samples} 组，请保持当前姿态。", flush=True)

        singular, max_rotation = calibration.check_rotation_excitation(samples)
        print(f"[excitation] rotation singular values={np.round(singular, 5).tolist()}, max relative rotation={max_rotation:.2f} deg", flush=True)
        T_base_camera, T_ee_tag, method, metrics, solver_metrics = calibration.solve_eye_to_hand(cv2, samples, weighting=args.weighting)
        camera_metadata = samples[-1]["camera_metadata"]
        calibration.write_outputs(args, samples, T_base_camera, T_ee_tag, method, metrics,
                                  solver_metrics, camera_metadata, args.tag_id)
        if metrics["translation_rms_m"] > 0.02 or metrics["rotation_rms_rad"] > math.radians(5):
            print("[warning] 残差偏大；此结果写入 manual 子目录，不要直接用于抓取。", flush=True)
        return 0
    finally:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        if arm is not None:
            try:
                arm.close()
            except Exception:
                pass
        if camera is not None:
            camera.close()


def cli():
    with runlog.session('calibrate_eye_to_hand_manual'):
        try:
            raise SystemExit(run(parse_args()))
        except KeyboardInterrupt:
            print("\n[manual-calibration] 用户退出。", file=sys.stderr)
            raise SystemExit(130)
        except Exception as exc:
            print(f"[manual-calibration] ERROR: {exc}", file=sys.stderr, flush=True)
            raise SystemExit(1)


if __name__ == "__main__":
    cli()
