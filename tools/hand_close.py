#!/usr/bin/env python3
"""Safely command a LinkerHand O6 to a calibrated partial/full close target.

Dry-run is the default. This script only controls the hand; it does not move A7.
O6 percent targets must be calibrated for the actual hand/object before execution.

"$HOME/.venvs/linkerbot-arm-jazzy/bin/python" -u tools/hand_close.py   --channel can2 --side left --target-percent 100 100 100 100 100 100   --speed 5 --timeout 60 --execute

"""
from __future__ import annotations

import argparse
import sys
import time

JOINTS = ("thumb_flex", "thumb_abd", "index", "middle", "ring", "pinky")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--channel", default="can2", help="O6 SocketCAN interface (detected on can2)")
    p.add_argument("--side", choices=("left", "right"), default="left")
    p.add_argument("--target-percent", nargs=6, type=int, metavar=("THUMB_FLEX", "THUMB_ABD", "INDEX", "MIDDLE", "RING", "PINKY"),
                   help="six calibrated O6 targets, 0..100; lower flexion values are more curled")
    p.add_argument("--speed", type=int, default=None,
                   help="explicit O6 speed setting, 1..255; raw SDK units, not rad/s")
    p.add_argument("--timeout", type=float, default=60.0, help="max time to observe close motion (s)")
    p.add_argument("--tolerance", type=int, default=3, help="angle feedback tolerance in percent points")
    p.add_argument("--execute", action="store_true", help="send speed/angle commands; default is read-only dry-run")
    return p.parse_args(argv)


def validate(args):
    if args.target_percent is not None and any(not 0 <= x <= 100 for x in args.target_percent):
        raise ValueError("--target-percent 每个值必须在 0..100")
    if args.execute and args.target_percent is None:
        raise ValueError("真机执行必须显式提供经现场校准的 --target-percent 六个关节目标")
    if args.execute and args.speed is None:
        raise ValueError("真机执行必须显式提供 --speed；SDK 使用原始计数，不等于物理速度单位")
    if args.speed is not None and not 1 <= args.speed <= 255:
        raise ValueError("--speed 必须在 1..255；避免 0 等特殊值")
    if args.timeout <= 0 or args.tolerance < 0:
        raise ValueError("timeout 必须为正，tolerance 不能为负")


def run(args):
    validate(args)
    try:
        from linkerbot_hand import HandDevice
        from linkerbot_transport.can import CANTransport
    except ImportError:
        # The workspace's ROS venv may not have these editable packages installed;
        # support the colocated source checkouts without modifying the venv.
        from pathlib import Path
        sdk_root = Path.home() / "robot_stack" / "sources"
        for relative in ("linkerbot-hand-python-sdk/src", "linkerbot-transport/src"):
            candidate = sdk_root / relative
            if candidate.is_dir():
                sys.path.insert(0, str(candidate))
        try:
            from linkerbot_hand import HandDevice
            from linkerbot_transport.can import CANTransport
        except ImportError as exc:
            raise RuntimeError("找不到 linkerbot_hand/linkerbot_transport；请 source ROS 2/安装手部 SDK") from exc

    hand = HandDevice(model="O6", side=args.side, transport=CANTransport(args.channel))
    try:
        hand.open()
        info = hand.get_device_info(timeout=1.0)
        if info.model != "O6" or info.side.value != args.side:
            raise RuntimeError(f"设备身份与指定 O6/{args.side} 不匹配：{info}")
        initial = hand.get_angles(timeout=1.0)
        print(f"[hand] connected: O6 {info.side.value}, serial={info.serial_number}, channel={args.channel}")
        print("[hand] joint order:", ", ".join(JOINTS))
        print("[hand] current percent:", list(initial.percent))
        try:
            limits = hand.get_current_limits(timeout=1.0)
            print("[hand] configured current-limit raw:", list(limits.raw))
        except Exception as exc:
            print(f"[hand] current-limit read unavailable: {type(exc).__name__}: {exc}")
        if args.target_percent is None:
            print("[dry-run] 仅查询状态；未发送角度命令。")
            return 0
        print("[target] percent:", args.target_percent)
        if not args.execute:
            print("[dry-run] 未发送闭合命令。用 --execute 并明确确认目标/速度后才会动作。")
            return 0

        print("[SAFETY] 请确认手指和物体间无人体/线缆夹入；急停可触达。电流保护不能保证软管、工件或手指不会受损。")
        try:
            input("按 Enter 发送 O6 目标；Ctrl-C 取消：")
        except EOFError as exc:
            raise RuntimeError("没有收到操作者确认，取消闭合") from exc

        speed_result = hand.set_speeds([args.speed] * 6).wait(timeout=1.0)
        print(f"[hand] speed command acknowledged: {speed_result}")
        command_result = hand.set_percent_angles(args.target_percent).wait(timeout=1.0)
        print(f"[hand] angle command acknowledged: {command_result}; observing feedback")

        deadline = time.monotonic() + args.timeout
        last_report = 0.0
        while time.monotonic() < deadline:
            time.sleep(0.5)
            sample = hand.get_angles(timeout=1.0)
            current = tuple(sample.percent)
            currents = None
            try:
                currents = tuple(hand.get_currents(timeout=1.0).raw)
            except Exception:
                pass
            reached = all(abs(float(a) - float(b)) <= args.tolerance
                          for a, b in zip(current, args.target_percent))
            now = time.monotonic()
            if reached:
                print(f"[done] 所有关节反馈进入目标角度容差：{list(current)}。此结果不代表已确认抓稳物体。")
                return 0
            # O6 angle targets are asynchronous and low speed can leave feedback
            # unchanged for multiple polls. Do not call that a stall or finish early.
            if now - last_report >= 2.0:
                print(f"[feedback] percent={list(current)} current_raw={list(currents) if currents is not None else 'n/a'}", flush=True)
                last_report = now
        print("[timeout] 未确认达到目标；目标命令可能仍由手部控制器执行。不要再次发送命令或自动抬升；检查手部/物体并确认当前角度。")
        return 2
    finally:
        hand.close()


if __name__ == "__main__":
    try:
        raise SystemExit(run(parse_args()))
    except KeyboardInterrupt:
        print("\n[hand] 操作者中断。检查手指/物体状态；脚本不会发送额外运动命令。", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"[hand_close] ERROR: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1)
