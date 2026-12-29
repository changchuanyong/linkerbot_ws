#!/usr/bin/env python3
"""Read-only A7 state recorder for a manually dragged left arm.

The script does not enable/disable motors, change control mode, or command motion.
Put the arm into a verified teach/backdrive mode using the robot's approved
hardware procedure before starting this logger.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import runlog

import argparse
import csv
from datetime import datetime, timezone
import math
from pathlib import Path
import select
import time

ROOT = Path(__file__).resolve().parents[1]
JOINTS = 7


def columns():
    result = ["elapsed_s", "host_monotonic_s", "host_utc"]
    for prefix in ("q_rad", "dq_rad_s", "tau_nm"):
        result.extend(f"{prefix}_j{i}" for i in range(1, JOINTS + 1))
    result.extend(("tcp_x_m", "tcp_y_m", "tcp_z_m", "tcp_rx_rad", "tcp_ry_rad", "tcp_rz_rad"))
    result.extend(f"age_{kind}_ms_j{i}" for kind in ("q", "dq", "tau") for i in range(1, JOINTS + 1))
    return result


def wait_for_enter(timeout: float) -> bool:
    """Return True if Enter was received, False on timeout."""
    ready, _, _ = select.select([sys.stdin], [], [], timeout)
    if not ready:
        return False
    sys.stdin.readline()
    return True


def run(args) -> int:
    try:
        from workspace_sdk import use_sdk
        use_sdk("arm")
        from linkerbot_arm import A7
    except ImportError as exc:
        raise RuntimeError("无法导入 linkerbot_arm；请使用 linkerbot-arm-jazzy venv") from exc

    output = args.output
    if output is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output = ROOT / "log" / "field" / f"left_arm_drag_state_{stamp}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)

    # Constructing A7 starts read-only feedback polling. No enable(), disable(),
    # set_control_mode(), or motion API is called in this script.
    from can_identity import resolve_arm
    can = resolve_arm(args.can, "left")
    arm = A7(side="left", interface_name=can, world_frame="urdf")
    rows = 0
    try:
        initial = arm.get_feedback()
        if not initial.is_fresh(args.max_feedback_age):
            raise RuntimeError("左臂反馈不新鲜/不完整；检查 CAN、机器人状态及是否有其他控制进程占用")
        print(f"[state] connected: side=left CAN={args.can}", flush=True)
        print("[safety] 本脚本只读，不会切换拖拽模式，也不会使能/失能或指令机械臂。", flush=True)
        print("[safety] 请先用机器人认可的硬件流程进入拖拽/示教模式；不要在伺服锁定时强行拖动。", flush=True)
        print(f"[record] 输出文件: {output}", flush=True)
        input("准备好后按 Enter 开始记录；Ctrl-C 退出且保留已记录数据：")

        start = time.monotonic()
        next_sample = start
        with output.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns())
            writer.writeheader()
            f.flush()
            print(f"[record] 正在记录，目标频率 {args.rate:g} Hz。拖拽结束后按 Enter 停止。", flush=True)
            while True:
                now = time.monotonic()
                if now < next_sample:
                    if sys.stdin.isatty():
                        if wait_for_enter(next_sample - now):
                            break
                    else:
                        time.sleep(next_sample - now)
                now = time.monotonic()
                feedback = arm.get_feedback()
                if not feedback.is_fresh(args.max_feedback_age):
                    raise RuntimeError("关节反馈失效或过期；停止记录。请检查 CAN/控制器状态。")
                angles = [j.angle for j in feedback.joints]
                velocities = [j.velocity for j in feedback.joints]
                torques = [j.torque for j in feedback.joints]
                pose = arm.forward_kinematics(angles)
                row = {
                    "elapsed_s": f"{now - start:.6f}",
                    "host_monotonic_s": f"{now:.6f}",
                    "host_utc": datetime.now(timezone.utc).isoformat(),
                }
                for prefix, values in (("q_rad", angles), ("dq_rad_s", velocities), ("tau_nm", torques)):
                    for i, value in enumerate(values, 1):
                        row[f"{prefix}_j{i}"] = f"{value:.8f}"
                for key, value in zip(
                    ("tcp_x_m", "tcp_y_m", "tcp_z_m", "tcp_rx_rad", "tcp_ry_rad", "tcp_rz_rad"),
                    (pose.x, pose.y, pose.z, pose.rx, pose.ry, pose.rz),
                ):
                    row[key] = f"{value:.8f}"
                for i, joint in enumerate(feedback.joints, 1):
                    for short, received in (("q", joint.angle_received_at),
                                            ("dq", joint.velocity_received_at),
                                            ("tau", joint.torque_received_at)):
                        age = max(0.0, now - received) * 1000 if received is not None else math.nan
                        row[f"age_{short}_ms_j{i}"] = f"{age:.3f}"
                writer.writerow(row)
                rows += 1
                if rows % args.flush_every == 0:
                    f.flush()
                next_sample += 1.0 / args.rate
                if next_sample < now - (1.0 / args.rate):
                    next_sample = now + 1.0 / args.rate
        print(f"[record] 完成：{rows} samples -> {output}", flush=True)
        return 0
    finally:
        try:
            arm.close()
        except Exception as exc:
            print(f"[warning] 关闭只读 CAN 连接时出现错误: {exc}", file=sys.stderr, flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--can", default="can1", help="左臂 CAN interface，默认 can1")
    parser.add_argument("--rate", type=float, default=20.0, help="记录频率 Hz，默认 20")
    parser.add_argument("--max-feedback-age", type=float, default=0.3, help="反馈新鲜度上限秒")
    parser.add_argument("--flush-every", type=int, default=10, help="每 N 行落盘一次")
    parser.add_argument("--output", type=Path, default=None, help="CSV 输出路径；默认写入 log/field/")
    args = parser.parse_args(argv)
    if not math.isfinite(args.rate) or not 0.5 <= args.rate <= 100:
        parser.error("--rate 必须在 0.5 到 100 Hz 之间")
    if not math.isfinite(args.max_feedback_age) or args.max_feedback_age <= 0:
        parser.error("--max-feedback-age 必须为正数")
    if args.flush_every <= 0:
        parser.error("--flush-every 必须为正整数")
    return args


if __name__ == "__main__":
    with runlog.session('record_drag_state'):
        try:
            raise SystemExit(run(parse_args()))
        except KeyboardInterrupt:
            print("\n[record] 用户中断；已写入的 CSV 数据保留。", file=sys.stderr, flush=True)
            raise SystemExit(130)
        except Exception as exc:
            print(f"[record] ERROR: {exc}", file=sys.stderr, flush=True)
            raise SystemExit(1)
