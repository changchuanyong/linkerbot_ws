#!/usr/bin/env python3
"""Record an O6 grasp sequence with four Enter events.

Sequence: Enter starts the trial, Enter closes the hand, Enter opens/releases
the hand, and Enter ends the trial. The script records real hand feedback and
never fabricates state. It is normally started by ``jepa demo.py
collect-drag-hand`` so the A7 state and head camera are recorded at the same
time.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import math
import select
import sys
import time
from pathlib import Path


JOINTS = ("thumb_flex", "thumb_abd", "index", "middle", "ring", "pinky")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", default="can_left_hand")
    parser.add_argument("--side", choices=("left", "right"), default="left")
    parser.add_argument("--open-percent", nargs=6, type=int, required=True,
                        metavar=("THUMB_FLEX", "THUMB_ABD", "INDEX", "MIDDLE", "RING", "PINKY"))
    parser.add_argument("--close-percent", nargs=6, type=int, required=True,
                        metavar=("THUMB_FLEX", "THUMB_ABD", "INDEX", "MIDDLE", "RING", "PINKY"))
    parser.add_argument("--speed", type=int, default=5)
    parser.add_argument("--rate", type=float, default=20.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true", help="Enter 时发送开合目标")
    return parser.parse_args(argv)


def _columns():
    columns = ["elapsed_s", "host_monotonic_s", "host_utc", "event", "target_mode"]
    columns += [f"target_percent_{name}" for name in JOINTS]
    columns += [f"state_percent_{name}" for name in JOINTS]
    columns += [f"current_raw_{name}" for name in JOINTS]
    return columns


def _validate(args):
    for name, values in (("open", args.open_percent), ("close", args.close_percent)):
        if any(value < 0 or value > 100 for value in values):
            raise ValueError(f"--{name}-percent 每个值必须在 0..100")
    if not 1 <= args.speed <= 255:
        raise ValueError("--speed 必须在 1..255")
    if args.rate <= 0:
        raise ValueError("--rate 必须为正数")


def _read_command():
    if not sys.stdin.isatty():
        return None
    ready, _, _ = select.select([sys.stdin], [], [], 0)
    if not ready:
        return None
    line = sys.stdin.readline().strip().lower()
    if line in {"q", "quit", "exit"}:
        return "quit"
    return "enter" if line == "" else None


def run(args) -> int:
    _validate(args)
    from workspace_sdk import use_sdk
    use_sdk("hand")
    from linkerbot_hand import HandDevice
    from linkerbot_transport.can import CANTransport
    from can_identity import resolve_hand

    channel = resolve_hand(args.channel, args.side)
    hand = HandDevice(model="O6", side=args.side, transport=CANTransport(channel))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    hand.open()
    try:
        info = hand.get_device_info(timeout=1.0)
        if info.model != "O6" or info.side.value != args.side:
            raise RuntimeError(f"手部身份不匹配：期望 O6/{args.side}，实际 {info}")
        initial = list(hand.get_angles(timeout=1.0).percent)
        print(f"[hand] connected: O6 {args.side}, serial={info.serial_number}, channel={channel}", flush=True)
        print(f"[hand] initial percent={initial}", flush=True)
        print("[hand] 操作顺序：Enter 开始采集 → Enter 闭合 → Enter 松开 → Enter 结束。", flush=True)
        if args.execute:
            print("[hand] 已启用真机开合命令；请确认手指和物体之间没有危险夹入。", flush=True)
        else:
            print("[hand] dry-run：只记录反馈，不发送开合命令。", flush=True)

        target = None
        target_mode = "none"
        phase = "wait_start"
        rows = 0
        start = time.monotonic()
        next_sample = start
        with args.output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=_columns())
            writer.writeheader()
            while True:
                command = _read_command()
                stop_after_sample = False
                if command == "quit":
                    break
                event = "sample"
                if command == "enter":
                    if phase == "wait_start":
                        phase = "active"
                        event = "start_capture"
                        print("[hand] 开始采集；下一次 Enter 闭合手。", flush=True)
                    elif phase == "active":
                        target = list(args.close_percent)
                        target_mode = "close"
                        phase = "closed"
                        event = "command_close"
                        if args.execute:
                            hand.set_speeds([args.speed] * 6).wait(timeout=1.0)
                            hand.set_percent_angles(target).wait(timeout=1.0)
                            print(f"[hand] 闭合: target={target}", flush=True)
                        else:
                            print(f"[hand] 闭合(dry-run): target={target}", flush=True)
                    elif phase == "closed":
                        target = list(args.open_percent)
                        target_mode = "open"
                        phase = "opened"
                        event = "command_open"
                        if args.execute:
                            hand.set_speeds([args.speed] * 6).wait(timeout=1.0)
                            hand.set_percent_angles(target).wait(timeout=1.0)
                            print(f"[hand] 松开: target={target}", flush=True)
                        else:
                            print(f"[hand] 松开(dry-run): target={target}", flush=True)
                    elif phase == "opened":
                        event = "end_capture"
                        print("[hand] 结束采集。", flush=True)
                        phase = "finished"
                        stop_after_sample = True
                if phase == "wait_start":
                    time.sleep(0.02)
                    continue

                now = time.monotonic()
                if now < next_sample:
                    time.sleep(next_sample - now)
                    now = time.monotonic()
                sample = hand.get_angles(timeout=1.0)
                state = list(sample.percent)
                currents = ["" for _ in JOINTS]
                try:
                    currents = list(hand.get_currents(timeout=1.0).raw)
                except Exception:
                    pass
                row = {
                    "elapsed_s": f"{now - start:.6f}",
                    "host_monotonic_s": f"{now:.6f}",
                    "host_utc": datetime.now(timezone.utc).isoformat(),
                    "event": event,
                    "target_mode": target_mode,
                }
                for name, value in zip(JOINTS, target or [""] * 6):
                    row[f"target_percent_{name}"] = value
                for name, value in zip(JOINTS, state):
                    row[f"state_percent_{name}"] = value
                for name, value in zip(JOINTS, currents):
                    row[f"current_raw_{name}"] = value
                writer.writerow(row)
                rows += 1
                if rows % 10 == 0:
                    stream.flush()
                if stop_after_sample:
                    stream.flush()
                    break
                next_sample = max(next_sample + 1.0 / args.rate, now)
        print(f"[hand] finished: {rows} samples -> {args.output}", flush=True)
        return 0
    finally:
        hand.close()


if __name__ == "__main__":
    try:
        raise SystemExit(run(parse_args()))
    except KeyboardInterrupt:
        print("\n[hand] 已中断；已保存已有数据。", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"[record_o6_state] ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
