#!/usr/bin/env python3
"""A7 只读探测：寄存器、反馈新鲜度、零位一致性；可选测使能下垂。

默认**不使能、不运动**。只有显式给 ``--enable-test`` 才会 enable，用来测
重力下垂，随后立即 disable。

用法
----
    # 阶段 0：只读
    python tools/hardware/arm_probe.py --can can_right_arm --side right

    # 阶段 1：测使能下垂（臂会短暂失能再使能，确认已托住或周围安全）
    python tools/hardware/arm_probe.py --can can_right_arm --side right --enable-test
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import runlog

import argparse
import math
import time

NUM_JOINTS = 7


def _parse_args(argv):
    parser = argparse.ArgumentParser(
        description="A7 只读探测（默认不使能、不运动）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--can", default="can_right_arm", help="CAN 接口，默认 can_right_arm")
    parser.add_argument(
        "--side", default="right", choices=("left", "right"), help="左臂 61-67 / 右臂 51-57"
    )
    parser.add_argument(
        "--tcp", nargs=3, type=float, default=[0.0, 0.0, 0.0], metavar=("DX", "DY", "DZ")
    )
    parser.add_argument("--world-frame", default="urdf", choices=("urdf", "maestro"))
    parser.add_argument(
        "--enable-test",
        action="store_true",
        help="使能并测下垂，随后立即失能（会短暂失能，臂可能掉一下）",
    )
    parser.add_argument(
        "--hold-seconds", type=float, default=1.0, help="使能后观察多久，默认 1.0"
    )
    parser.add_argument(
        "--max-age", type=float, default=0.05, help="反馈新鲜度阈值 s，默认 0.05"
    )
    parser.add_argument(
        "--countdown", type=float, default=3.0, help="使能前倒计时 s，默认 3.0"
    )
    return parser.parse_args(argv)


def _pose_line(pose) -> str:
    return (
        f"({pose.x:+.4f}, {pose.y:+.4f}, {pose.z:+.4f}, "
        f"{pose.rx:+.4f}, {pose.ry:+.4f}, {pose.rz:+.4f})"
    )


def _print_joints(arm) -> None:
    feedback = arm.get_feedback()
    fresh = feedback.is_fresh(0.05)
    print(
        f"\n{'J':>2} {'angle':>9} {'ctrl':>9} {'delta':>8} "
        f"{'vel':>8} {'torque':>9} {'temp':>6} {'kp':>7} {'vel_kp':>7} {'vel_ki':>7}"
    )
    angles = arm.get_angles()
    control = arm.get_control_angles()
    velocities = arm.get_velocities()
    torques = arm.get_torques()
    temperatures = arm.get_temperatures()
    for index, motor in enumerate(arm._motors):
        print(
            f"{index + 1:>2} {angles[index]:>9.4f} {control[index]:>9.4f} "
            f"{control[index] - angles[index]:>8.4f} {velocities[index]:>8.4f} "
            f"{torques[index]:>9.3f} {temperatures[index]:>6.1f} "
            f"{motor._position_kp:>7.2f} {motor._velocity_kp:>7.3f} "
            f"{motor._velocity_ki:>7.3f}"
        )
    print(f"\n反馈新鲜（<0.05s，7 关节完整）：{fresh}")
    print(f"电机使能状态：{[bool(motor._enabled) for motor in arm._motors]}")
    print(f"控制速度 0x1C：{[round(value, 3) for value in arm.get_control_velocities()]}")
    print(f"控制加速度 0x1D：{[round(value, 3) for value in arm.get_control_acceleration()]}")


def main(argv=None) -> int:
    args = _parse_args(argv)

    try:
        from workspace_sdk import use_sdk
        use_sdk("arm")
        from linkerbot_arm import A7
    except ImportError as error:
        print(f"无法导入 linkerbot_arm：{error}", file=sys.stderr)
        return 5

    from can_identity import resolve_arm

    try:
        can = resolve_arm(args.can, args.side)
    except Exception as error:  # noqa: BLE001 - 身份识别失败要原始原因
        print(f"CAN 接口识别失败（{args.can} / side={args.side}）：{error}", file=sys.stderr)
        return 5
    try:
        arm = A7(
            side=args.side,
            interface_name=can,
            tcp_offset=list(args.tcp),
            world_frame=args.world_frame,
        )
    except Exception as error:  # noqa: BLE001 - 连接失败要原始原因
        print(f"连接失败（CAN {can}）：{error}", file=sys.stderr)
        return 5

    enabled_by_us = False
    try:
        print(f"CAN {can} / side={args.side} / world_frame={args.world_frame}")
        print(f"TCP 偏移：{list(args.tcp)}")
        print(f"关节限位：{[tuple(round(v, 3) for v in limit) for limit in arm.get_joint_limits()]}")
        print(f"当前 TCP：{_pose_line(arm.get_pose())}")
        _print_joints(arm)

        if not args.enable_test:
            print("\n未指定 --enable-test：保持失能状态，未发送任何运动指令")
            return 0

        before = arm.get_pose()
        print(f"\n将在 {args.countdown:.0f}s 后使能（Ctrl+C 取消）...")
        time.sleep(args.countdown)

        arm.enable()
        enabled_by_us = True
        print(f"已使能，观察 {args.hold_seconds:.1f}s ...")
        time.sleep(args.hold_seconds)
        after = arm.get_pose()

        drop = math.dist(
            (before.x, before.y, before.z), (after.x, after.y, after.z)
        )
        print(f"使能前 TCP：{_pose_line(before)}")
        print(f"使能后 TCP：{_pose_line(after)}")
        print(f"位置变化：{drop * 1000:.3f} mm")
        print(f"判据（< 5 mm）：{'通过' if drop < 0.005 else '不通过，先查重力矩/KP'}")
        return 0 if drop < 0.005 else 4
    except KeyboardInterrupt:
        print("\n已中断", file=sys.stderr)
        return 130
    finally:
        if enabled_by_us:
            try:
                arm.disable()
                print("已失能")
            except Exception as error:  # noqa: BLE001 - 清理只报告
                print(f"disable 失败：{error}", file=sys.stderr)
        try:
            arm.close()
        except Exception as error:  # noqa: BLE001
            print(f"close 失败：{error}", file=sys.stderr)


if __name__ == "__main__":
    with runlog.session('arm_probe'):
        sys.exit(main())
