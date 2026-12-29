#!/usr/bin/env python3
"""Conservatively replay a recorded left-A7 joint-space drag path.

Dry-run by default. Uses low-speed, blocking joint moves through a simplified
sequence of the recorded joint states; it does not reproduce the original timing.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import runlog

import argparse
import csv
import math
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
N_JOINTS = 7


def latest_record():
    files = sorted((ROOT / "log" / "field").glob("left_arm_drag_state_*.csv"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise FileNotFoundError("log/field/ 下没有 left_arm_drag_state_*.csv 记录文件")
    return files[-1]


def load_path(path):
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = [f"q_rad_j{i}" for i in range(1, N_JOINTS + 1)]
        if not reader.fieldnames or any(key not in reader.fieldnames for key in required):
            raise ValueError("CSV 缺少 q_rad_j1..q_rad_j7 关节角字段；请使用 record_drag_state.py 生成的文件")
        rows = list(reader)
    if len(rows) < 2:
        raise ValueError("记录至少需要两个状态点")
    q = np.asarray([[float(row[key]) for key in required] for row in rows], dtype=float)
    t = np.asarray([float(row.get("elapsed_s", i)) for i, row in enumerate(rows)], dtype=float)
    if not np.isfinite(q).all() or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("CSV 中关节角/时间无效，或时间戳不是严格递增")
    return t, q


def simplify_path(points: np.ndarray, tolerance: float) -> np.ndarray:
    """Ramer-Douglas-Peucker simplification in joint-space max norm."""
    keep = {0, len(points) - 1}
    stack = [(0, len(points) - 1)]
    while stack:
        start, end = stack.pop()
        a, b = points[start], points[end]
        segment = b - a
        denom = float(segment @ segment)
        best_distance, best_index = -1.0, None
        for i in range(start + 1, end):
            if denom > 1e-15:
                u = float(np.clip(((points[i] - a) @ segment) / denom, 0.0, 1.0))
                projection = a + u * segment
            else:
                projection = a
            distance = float(np.max(np.abs(points[i] - projection)))
            if distance > best_distance:
                best_distance, best_index = distance, i
        if best_index is not None and best_distance > tolerance:
            keep.add(best_index)
            stack.extend(((start, best_index), (best_index, end)))
    return points[sorted(keep)]


def bound_steps(points: np.ndarray, max_step: float) -> np.ndarray:
    out = [points[0]]
    for goal in points[1:]:
        start = out[-1]
        n = max(1, int(math.ceil(float(np.max(np.abs(goal - start))) / max_step)))
        out.extend((start + (goal - start) * (i / n) for i in range(1, n + 1)))
    return np.asarray(out)


def wait_settled(arm, target, timeout):
    deadline = time.monotonic() + timeout
    stable = 0
    while time.monotonic() < deadline:
        feedback = arm.get_feedback()
        if feedback.is_fresh(0.3):
            q = np.asarray([j.angle for j in feedback.joints])
            dq = np.asarray([j.velocity for j in feedback.joints])
            error = float(np.max(np.abs(q - target)))
            if error <= 0.05 and float(np.max(np.abs(dq))) <= 0.12:
                stable += 1
                if stable >= 3:
                    return error
            else:
                stable = 0
        time.sleep(0.02)
    return None


def run(args):
    source = args.input or latest_record()
    t, recorded = load_path(source)
    if args.reverse:
        recorded = recorded[::-1].copy()
        t = t[-1] - t[::-1]
    try:
        from workspace_sdk import use_sdk
        use_sdk("arm")
        from linkerbot_arm import A7
    except ImportError as exc:
        raise RuntimeError("无法导入 linkerbot_arm；请使用 linkerbot-arm-jazzy venv") from exc

    from can_identity import resolve_arm
    can = resolve_arm(args.can, "left")
    arm = A7(side="left", interface_name=can, world_frame="urdf")
    enabled = False
    try:
        feedback = arm.get_feedback()
        if not feedback.is_fresh(0.3):
            raise RuntimeError("左臂反馈不新鲜；检查 CAN 及是否有其他控制进程")
        current = np.asarray([j.angle for j in feedback.joints])
        limits = arm.get_joint_limits()
        # Resume from the recorded sample nearest to the robot's actual state.
        # The first commanded path explicitly bridges current -> nearest sample
        # at the same max joint step as the rest of the replay.
        distances = np.max(np.abs(recorded - current[None, :]), axis=1)
        nearest_index = int(np.argmin(distances))
        nearest_error = float(distances[nearest_index])
        if nearest_error > args.max_start_delta:
            raise RuntimeError(
                f"当前姿态离记录轨迹最近点仍有 {nearest_error:.3f} rad，超过衔接上限 {args.max_start_delta:.3f} rad；拒绝从远处自动接入"
            )
        remaining = recorded[nearest_index:]
        if len(remaining) < 2:
            raise RuntimeError("当前状态最近的是记录最后一点，后面没有可回放轨迹；可尝试 --reverse")
        reduced = simplify_path(remaining, args.simplify_tolerance)
        replay_path = np.vstack((current, reduced))
        waypoints = bound_steps(replay_path, args.max_step)
        for i, (low, high) in enumerate(limits):
            if np.any(waypoints[:, i] < low) or np.any(waypoints[:, i] > high):
                raise RuntimeError(f"记录轨迹第 {i+1} 关节超出 SDK 关节限位 [{low:.3f}, {high:.3f}] rad")
        nearest_sample_time = float(t[nearest_index])
        initial_bridge = float(np.max(np.abs(waypoints[1] - current))) if len(waypoints) > 1 else 0.0
        print(f"[replay] file={source}", flush=True)
        print(f"[replay] recorded={len(recorded)} samples / {t[-1]:.2f}s; nearest sample={nearest_index} at {nearest_sample_time:.2f}s; remaining simplified={len(reduced)}; commanded waypoints={len(waypoints)-1}", flush=True)
        print(f"[robot] current joints={np.round(current, 4).tolist()}", flush=True)
        print(f"[replay] current→nearest recorded state max joint difference={nearest_error:.3f} rad; initial commanded step={initial_bridge:.3f} rad", flush=True)
        print(f"[replay] direction={'reverse' if args.reverse else 'forward'}; joint step <= {args.max_step:.3f} rad; speed={args.velocity:.3f} rad/s", flush=True)
        print("[safety] dry-run only unless --execute; no collision checking. The original recording timing is not replayed. First, it will move slowly from the current pose to the nearest recorded state.", flush=True)
        if not args.execute:
            print("[dry-run] 未使能、未运动。", flush=True)
            return 0

        input("清空工作区、确认轨迹沿途无障碍且急停可触达；确认机械臂已退出拖拽模式后按 Enter 执行：")
        arm.enable()
        enabled = True
        arm.set_velocities([args.velocity] * N_JOINTS)
        arm.set_accelerations([args.acceleration] * N_JOINTS)
        print(f"[move] 从当前姿态缓慢接入记录轨迹，再不间断地逐段回放到记录最终状态；Ctrl-C 尝试软件急停。", flush=True)
        for idx, waypoint in enumerate(waypoints[1:], start=1):
            arm.move_j(waypoint.tolist())
            error = wait_settled(arm, waypoint, args.settle_timeout)
            if error is None:
                try:
                    arm.emergency_stop()
                except Exception:
                    pass
                raise RuntimeError(f"第 {idx} 段未在时限内到位，已请求停止")
            print(f"[move] {idx}/{len(waypoints)-1} settled; joint error={error:.4f} rad", flush=True)
        print("[done] 回放结束，机械臂保持使能在末端姿态。", flush=True)
        while input("输入 release 仅在已安全接管/支撑机械臂后失能；其他输入继续保持：").strip().lower() != "release":
            print("[hold] 继续保持当前位置。", flush=True)
        arm.disable()
        enabled = False
        return 0
    except KeyboardInterrupt:
        if enabled:
            try:
                arm.emergency_stop()
            except Exception:
                pass
        raise
    except Exception:
        if enabled:
            try:
                arm.emergency_stop()
            except Exception:
                pass
        raise
    finally:
        # If enabled, keep the session/heartbeat alive rather than unexpectedly
        # dropping the arm. Normal release explicitly disables above.
        if not enabled:
            try:
                arm.close()
            except Exception:
                pass
        else:
            print("[safety] 臂仍保持使能；请保持脚本运行并现场接管。", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=None, help="CSV 路径；默认选择 log/field/ 中最新记录")
    parser.add_argument("--can", default="can1")
    parser.add_argument("--execute", action="store_true", help="允许真机执行；默认只读预检")
    parser.add_argument("--reverse", action="store_true", help="反向回放记录轨迹")
    parser.add_argument("--velocity", type=float, default=0.08, help="每关节速度上限 rad/s")
    parser.add_argument("--acceleration", type=float, default=1.0, help="加速度 rad/s²；SDK 最小 1.0")
    parser.add_argument("--max-step", type=float, default=0.12, help="关节路点最大步长 rad")
    parser.add_argument("--max-start-delta", type=float, default=0.6,
                        help="当前姿态到记录轨迹最近点的最大衔接距离 rad")
    parser.add_argument("--simplify-tolerance", type=float, default=0.015, help="轨迹简化误差上限 rad")
    parser.add_argument("--settle-timeout", type=float, default=5.0)
    args = parser.parse_args(argv)
    if not 0 < args.velocity <= 0.3:
        parser.error("--velocity 必须在 (0, 0.3] rad/s 内")
    if not 1.0 <= args.acceleration <= 2.0:
        parser.error("--acceleration 必须在 [1, 2] rad/s² 内")
    if not 0 < args.max_step <= 0.2:
        parser.error("--max-step 必须在 (0, 0.2] rad 内")
    if not 0 < args.max_start_delta <= 0.8:
        parser.error("--max-start-delta 必须在 (0, 0.8] rad 内")
    if not 0 <= args.simplify_tolerance <= 0.05:
        parser.error("--simplify-tolerance 必须在 [0, 0.05] rad 内")
    if args.settle_timeout <= 0:
        parser.error("--settle-timeout 必须为正")
    return args


if __name__ == "__main__":
    with runlog.session('replay_drag_state'):
        try:
            raise SystemExit(run(parse_args()))
        except KeyboardInterrupt:
            raise SystemExit("中断：已尝试软件急停；请现场确认机械臂状态")
        except Exception as exc:
            print(f"[replay] ERROR: {exc}", file=sys.stderr, flush=True)
            raise SystemExit(1)
