#!/usr/bin/env python3
"""Replay a recorded A7 arm path and O6 close/open events together."""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "teach"))
from replay_drag_state import bound_steps, load_path, simplify_path, wait_settled  # noqa: E402

HAND_JOINTS = ("thumb_flex", "thumb_abd", "index", "middle", "ring", "pinky")


def load_hand_events(path: Path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"手部 CSV 为空: {path}")
    required = {"elapsed_s", "event"} | {f"target_percent_{name}" for name in HAND_JOINTS}
    missing = sorted(required - set(rows[0]))
    if missing:
        raise ValueError(f"手部 CSV 缺少字段: {missing}")
    first = float(rows[0]["elapsed_s"])
    duration = max(float(rows[-1]["elapsed_s"]) - first, 1e-9)
    events = []
    for row in rows:
        if row.get("event") not in {"command_close", "command_open"}:
            continue
        target = [float(row[f"target_percent_{name}"]) for name in HAND_JOINTS]
        if any(not math.isfinite(value) or not 0 <= value <= 100 for value in target):
            raise ValueError(f"手部目标百分比无效: {target}")
        fraction = (float(row["elapsed_s"]) - first) / duration
        events.append({"event": row["event"], "target": target, "fraction": min(1.0, max(0.0, fraction))})
    if not events:
        raise ValueError("手部 CSV 中没有 command_close/command_open 事件")
    return events


def schedule_hand_events(events, total_steps: int, open_offset_steps: int):
    """Convert recorded fractions to replay steps and move only the open event earlier."""
    if total_steps < 1:
        raise ValueError("机械臂回放步数必须为正数")
    if open_offset_steps < 0:
        raise ValueError("open_offset_steps 不能为负数")

    scheduled = []
    previous_step = 0
    close_step = None
    for event in events:
        original_step = min(total_steps, max(1, int(round(event["fraction"] * total_steps))))
        step = original_step
        if event["event"] == "command_open":
            step = max(1, original_step - open_offset_steps)
            if close_step is not None:
                step = max(close_step + 1, step)
        step = max(previous_step + 1, step)
        step = min(total_steps, step)
        if event["event"] == "command_close":
            close_step = step
        scheduled.append({**event, "original_step": original_step, "step": step})
        previous_step = step
    return scheduled


def run(args) -> int:
    arm_path = Path(args.arm_input).expanduser().resolve()
    hand_path = Path(args.hand_input).expanduser().resolve()
    _, recorded = load_path(arm_path)
    hand_events = load_hand_events(hand_path)

    try:
        from workspace_sdk import use_sdk
        use_sdk("arm")
        from linkerbot_arm import A7
        use_sdk("hand")
        from linkerbot_hand import HandDevice
        from linkerbot_transport.can import CANTransport
        from can_identity import resolve_arm, resolve_hand
    except ImportError as exc:
        raise RuntimeError("无法导入 A7/O6 SDK；请使用 linkerbot-arm-jazzy venv") from exc

    arm = A7(side="left", interface_name=resolve_arm(args.can, "left"), world_frame="urdf")
    hand = HandDevice(model="O6", side=args.hand_side, transport=CANTransport(resolve_hand(args.hand_channel, args.hand_side)))
    enabled = False
    try:
        feedback = arm.get_feedback()
        if not feedback.is_fresh(0.3):
            raise RuntimeError("左臂反馈不新鲜；检查 CAN 及机器人状态")
        current = np.asarray([joint.angle for joint in feedback.joints], dtype=float)
        distances = np.max(np.abs(recorded - current[None, :]), axis=1)
        nearest = int(np.argmin(distances))
        nearest_error = float(distances[nearest])
        if nearest_error > args.max_start_delta:
            raise RuntimeError(f"当前姿态到记录轨迹最近点差异 {nearest_error:.3f} rad，超过 {args.max_start_delta:.3f} rad")
        remaining = recorded[nearest:]
        if len(remaining) < 2:
            raise RuntimeError("当前状态已在轨迹末端，无法回放")
        reduced = simplify_path(remaining, args.simplify_tolerance)
        waypoints = bound_steps(np.vstack((current, reduced)), args.max_step)
        hand_events = schedule_hand_events(hand_events, len(waypoints) - 1, args.open_offset_steps)
        limits = arm.get_joint_limits()
        for index, (low, high) in enumerate(limits):
            if np.any(waypoints[:, index] < low) or np.any(waypoints[:, index] > high):
                raise RuntimeError(f"记录轨迹第 {index + 1} 关节超出 SDK 限位 [{low:.3f}, {high:.3f}] rad")

        print(f"[replay] A7={arm_path}", flush=True)
        print(
            f"[replay] O6={hand_path}; events={[(event['event'], event['step']) for event in hand_events]}; "
            f"open_offset_steps={args.open_offset_steps}",
            flush=True,
        )
        print("[safety] dry-run only unless --execute；将同时控制 A7 和 O6。", flush=True)
        if not args.execute:
            print("[dry-run] 未使能、未运动、未控制灵巧手。", flush=True)
            return 0

        input("确认工作区清空、手指无夹入风险、急停可触达；按 Enter 执行 A7+O6 回放：")
        hand.open()
        info = hand.get_device_info(timeout=1.0)
        if info.model != "O6" or info.side.value != args.hand_side:
            raise RuntimeError(f"手部身份不匹配：期望 O6/{args.hand_side}，实际 {info}")
        arm.enable()
        enabled = True
        arm.set_velocities([args.velocity] * 7)
        arm.set_accelerations([args.acceleration] * 7)
        event_index = 0
        for step_index, waypoint in enumerate(waypoints[1:], start=1):
            while event_index < len(hand_events) and hand_events[event_index]["step"] <= step_index:
                event = hand_events[event_index]
                hand.set_speeds([args.hand_speed] * 6).wait(timeout=1.0)
                hand.set_percent_angles(event["target"]).wait(timeout=3.0)
                print(f"[hand] {event['event']}: {event['target']}", flush=True)
                event_index += 1
            arm.move_j(waypoint.tolist())
            error = wait_settled(arm, waypoint, args.settle_timeout)
            if error is None:
                try:
                    arm.emergency_stop()
                except Exception:
                    pass
                raise RuntimeError(f"A7 第 {step_index} 段未到位，已请求停止")
        while event_index < len(hand_events):
            event = hand_events[event_index]
            hand.set_speeds([args.hand_speed] * 6).wait(timeout=1.0)
            hand.set_percent_angles(event["target"]).wait(timeout=3.0)
            print(f"[hand] {event['event']}: {event['target']}", flush=True)
            event_index += 1
        print("[done] A7+O6 抓取轨迹回放完成。", flush=True)
        while input("输入 release 才失能机械臂；其他输入继续保持：").strip().lower() != "release":
            print("[hold] 继续保持当前位置。", flush=True)
        arm.disable()
        enabled = False
        return 0
    except BaseException:
        if enabled:
            try:
                arm.emergency_stop()
                print("[safety] 回放中断，已请求急停。", flush=True)
            except Exception:
                print("[safety] 回放中断且急停请求失败；请立即按下物理急停！", flush=True)
        raise
    finally:
        try:
            hand.close()
        except Exception:
            pass
        if enabled:
            print("[safety] A7 仍保持使能；进程即将退出，请现场接管。", flush=True)
        else:
            try:
                arm.close()
            except Exception:
                pass


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm-input", type=Path, required=True)
    parser.add_argument("--hand-input", type=Path, required=True)
    parser.add_argument("--can", default="can_left_arm")
    parser.add_argument("--hand-channel", default="can_left_hand")
    parser.add_argument("--hand-side", choices=("left", "right"), default="left")
    parser.add_argument("--hand-speed", type=int, default=5)
    parser.add_argument("--open-offset-steps", type=int, default=0, help="仅将 command_open 提前指定的机械臂回放步数")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--velocity", type=float, default=0.05)
    parser.add_argument("--acceleration", type=float, default=1.0)
    parser.add_argument("--max-step", type=float, default=0.08)
    parser.add_argument("--max-start-delta", type=float, default=0.6)
    parser.add_argument("--simplify-tolerance", type=float, default=0.015)
    parser.add_argument("--settle-timeout", type=float, default=5.0)
    args = parser.parse_args(argv)
    if not 0 < args.velocity <= 0.3 or not 1.0 <= args.acceleration <= 2.0 or not 0 < args.max_step <= 0.2:
        parser.error("速度、加速度或最大步长超出安全范围")
    if not 1 <= args.hand_speed <= 255:
        parser.error("--hand-speed 必须在 1..255 内")
    if args.open_offset_steps < 0:
        parser.error("--open-offset-steps 不能为负数")
    return args


if __name__ == "__main__":
    try:
        raise SystemExit(run(parse_args()))
    except KeyboardInterrupt:
        raise SystemExit(130)
    except Exception as exc:
        print(f"[replay_grasp_state] ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
