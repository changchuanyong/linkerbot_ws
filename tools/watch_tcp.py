#!/usr/bin/env python3
"""在终端以 30 Hz 刷新 A7 机械臂的 TCP 位姿。"""

import runlog
import argparse
import math
import sys
import time

REFRESH_HZ = 30
MAX_FEEDBACK_AGE_S = 0.3
DEFAULT_CAN = {"right": "can_right_arm", "left": "can_left_arm"}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", choices=DEFAULT_CAN, default="right", help="臂侧，默认 right")
    parser.add_argument("--can", help="CAN 接口，默认右臂 can_right_arm / 左臂 can_left_arm")
    parser.add_argument(
        "--tcp", nargs=3, type=float, default=(0.0, 0.0, 0.0),
        metavar=("DX", "DY", "DZ"), help="末端坐标系下的 TCP 偏移（米），默认 0 0 0",
    )
    args = parser.parse_args(argv)
    if not all(math.isfinite(offset) for offset in args.tcp):
        parser.error("--tcp 的 3 个值必须是有限数")
    requested = args.can if args.can is not None else DEFAULT_CAN[args.side]

    try:
        from workspace_sdk import use_sdk
        use_sdk("arm")
        from linkerbot_arm import A7
        from can_identity import resolve_arm

        can = resolve_arm(requested, args.side)
        with A7(
            side=args.side,
            interface_name=can,
            tcp_offset=list(args.tcp),
            world_frame="urdf",
        ) as arm:
            watch(arm, args.side, can)
    except KeyboardInterrupt:
        return 130
    except ImportError as exc:
        print(f"无法导入 SDK，请 source ROS 并使用 linkerbot-arm-jazzy venv：{exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"读取 A7 TCP 失败（{args.side} / {can}）：{exc}", file=sys.stderr)
        return 1
    return 0


def watch(arm, side: str, can: str) -> None:
    terminal = sys.stdout.isatty()
    prefix, end = ("\r\x1b[2K", "") if terminal else ("", "\n")
    print(f"A7 {side} / {can} | URDF 基座 | {REFRESH_HZ} Hz | Ctrl+C 退出", file=sys.stderr, flush=True)
    period = 1.0 / REFRESH_HZ
    next_refresh = time.monotonic()
    try:
        while True:
            delay = next_refresh - time.monotonic()
            if delay > 0:
                time.sleep(delay)

            feedback = arm.get_feedback()
            if feedback.is_fresh(MAX_FEEDBACK_AGE_S):
                pose = arm.forward_kinematics([joint.angle for joint in feedback.joints])
                line = (
                    f"xyz[m] {pose.x:+.5f} {pose.y:+.5f} {pose.z:+.5f}  "
                    f"rx/ry/rz[rad] {pose.rx:+.5f} {pose.ry:+.5f} {pose.rz:+.5f}"
                )
            else:
                line = "等待有效的关节反馈…" if feedback.connected else "CAN 连接已断开"
            print(prefix + line, end=end, flush=True)

            next_refresh += period
            now = time.monotonic()
            if next_refresh <= now:
                # 跳过已错过的刷新周期，避免恢复后连续补刷。
                missed = math.floor((now - next_refresh) / period) + 1
                next_refresh += missed * period
    finally:
        if terminal:
            print(flush=True)


if __name__ == "__main__":
    with runlog.session('watch_tcp'):
        raise SystemExit(main())
