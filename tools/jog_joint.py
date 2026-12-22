#!/usr/bin/env python3
"""单关节微动，用于阶段 2 的最小风险运动测试。

用法
----
    python tools/jog_joint.py --joint 7 --delta 0.05
    python tools/jog_joint.py --joint 3 --delta -0.05 --velocity 0.1
"""

from __future__ import annotations

import argparse
import sys
import time

NUM_JOINTS = 7

SETTLE_SPEED = 0.1  # rad/s
SETTLE_SAMPLES = 3
FEEDBACK_MAX_AGE = 0.2  # s
SAMPLE_INTERVAL = 0.01  # s


def _settle(arm, timeout: float) -> bool:
    """等关节速度连续低于阈值；move_j 返回只是估算时长到了。"""
    deadline = time.monotonic() + timeout
    stable = 0
    while time.monotonic() < deadline:
        feedback = arm.get_feedback()
        if feedback.is_fresh(FEEDBACK_MAX_AGE) and (
            max(abs(joint.velocity) for joint in feedback.joints) < SETTLE_SPEED
        ):
            stable += 1
            if stable >= SETTLE_SAMPLES:
                return True
        else:
            stable = 0
        time.sleep(SAMPLE_INTERVAL)
    return False


def _parse_args(argv):
    parser = argparse.ArgumentParser(description="A7 单关节微动")
    parser.add_argument("--can", default="can0")
    parser.add_argument(
        "--side", default="right", choices=("left", "right")
    )
    parser.add_argument("--joint", type=int, required=True, help="关节号 1-7")
    parser.add_argument("--delta", type=float, required=True, help="增量 rad，可负")
    parser.add_argument("--velocity", type=float, default=0.2, help="rad/s，默认 0.2")
    parser.add_argument("--acceleration", type=float, default=2.0, help="rad/s²，默认 2.0")
    parser.add_argument(
        "--max-delta", type=float, default=0.5, help="单次增量上限 rad，默认 0.5"
    )
    parser.add_argument(
        "--settle-timeout", type=float, default=2.0, help="静止等待上限 s，默认 2.0"
    )
    args = parser.parse_args(argv)
    if not 1 <= args.joint <= NUM_JOINTS:
        parser.error(f"--joint 必须在 1-{NUM_JOINTS}")
    if not 0.0 < args.max_delta <= 1.0:
        parser.error("--max-delta 必须在 (0, 1] rad")
    if abs(args.delta) > args.max_delta:
        parser.error(f"--delta 绝对值超过 --max-delta {args.max_delta}")
    if not 0.0 < args.velocity <= 50.0:
        parser.error("--velocity 必须在 (0, 50] rad/s")
    if not 1.0 <= args.acceleration <= 50.0:
        parser.error("--acceleration 必须在 [1, 50] rad/s²")
    return args


def main(argv=None) -> int:
    args = _parse_args(argv)

    try:
        from workspace_sdk import use_sdk
        use_sdk("arm")
        from linkerbot_arm import A7
    except ImportError as error:
        print(f"无法导入 linkerbot_arm：{error}", file=sys.stderr)
        return 5

    try:
        from can_identity import resolve_arm
        can = resolve_arm(args.can, args.side)
        arm = A7(side=args.side, interface_name=can)
    except Exception as error:  # noqa: BLE001
        print(f"连接失败（CAN {args.can}）：{error}", file=sys.stderr)
        return 5

    index = args.joint - 1
    enabled = False
    try:
        before = arm.get_angles()
        target = list(before)
        target[index] += args.delta
        print(f"J{args.joint} 当前 {before[index]:+.4f} → 目标 {target[index]:+.4f}")

        arm.enable()
        enabled = True
        arm.set_velocities([args.velocity] * NUM_JOINTS)
        arm.set_accelerations([args.acceleration] * NUM_JOINTS)

        try:
            arm.move_j(target, blocking=True)
        except Exception as error:  # noqa: BLE001
            print(f"运动失败：{error}", file=sys.stderr)
            try:
                arm.emergency_stop()
            except Exception as stop_error:  # noqa: BLE001
                print(f"急停失败：{stop_error}", file=sys.stderr)
            return 3

        settled = _settle(arm, args.settle_timeout)
        after = arm.get_angles()
        achieved = after[index] - before[index]
        error_rad = abs(achieved - args.delta)
        print(f"J{args.joint} 实测变化 {achieved:+.4f}（期望 {args.delta:+.4f}）")
        print(f"静止判定：{'是' if settled else f'否（超过 {args.settle_timeout:.1f}s）'}")
        print(f"偏差 {error_rad:.4f} rad，判据 < 0.01：{'通过' if error_rad < 0.01 else '不通过'}")
        return 0 if error_rad < 0.01 else 4
    except KeyboardInterrupt:
        print("\n已中断", file=sys.stderr)
        return 130
    finally:
        if enabled:
            try:
                arm.disable()
            except Exception as error:  # noqa: BLE001
                print(f"disable 失败：{error}", file=sys.stderr)
        try:
            arm.close()
        except Exception as error:  # noqa: BLE001
            print(f"close 失败：{error}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
