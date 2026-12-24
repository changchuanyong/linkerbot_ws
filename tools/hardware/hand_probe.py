#!/usr/bin/env python3
"""O6 灵巧手探测：发现、读取身份与关节角，可选一次绝对指位测试。

默认**不运动**。只有显式给 ``--close-test`` 才会下发一次闭合指令，随后恢复到
起始角度。手没有"使能/失能"之分，通电即保持位置，所以脚本不做使能管理。

前提：``linkerbot-hand`` SDK 与 ``python-can`` 已装进运行环境的 venv，且只指定
一只接在已核实接口上的手（经典 CAN，1 Mbit/s）。

用法
----
    # 阶段 0：只读，握手身份 + 读一次角度和故障字节
    python tools/hardware/hand_probe.py --can can_left_hand

    # 阶段 1：绝对指位再复位（手指会动，先清空手部周围）
    python tools/hardware/hand_probe.py --can can_left_hand --close-test --percent 10
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import runlog

import argparse
import time

EXIT_OK = 0
EXIT_BAD_ARG = 2
EXIT_MOTION = 3
EXIT_READ = 4
EXIT_CONNECT = 5
EXIT_INTERRUPTED = 130

DEFAULT_CAN = "can_left_hand"


def _format(values) -> str:
    return "[" + ", ".join(f"{value:g}" for value in values) + "]"


def _describe(info) -> str:
    side = getattr(info.side, "value", info.side)
    parts = [
        f"型号={info.model}",
        f"侧别={side}",
        f"序列号={info.serial_number}",
        f"产品码={info.product_code}",
    ]
    if info.firmware_version is not None:
        parts.append(f"固件={info.firmware_version.text}")
    return " ".join(parts)


def _countdown(seconds: float) -> None:
    remaining = max(0.0, float(seconds))
    while remaining > 0:
        print(f"  {remaining:.0f} s", flush=True)
        step = min(1.0, remaining)
        time.sleep(step)
        remaining -= step


def run(args) -> int:
    if args.percent is not None and not 0.0 < args.percent <= 100.0:
        print("--percent 必须在 (0, 100] 内", file=sys.stderr)
        return EXIT_BAD_ARG

    try:
        from workspace_sdk import use_sdk
        use_sdk("hand")
        from linkerbot_hand import (
            DiscoveryConfig,
            HandSide,
            SocketCANDiscoverySource,
            TransportKind,
            discover_hands,
        )
    except ImportError as error:
        print(f"无法导入 linkerbot_hand：{error}", file=sys.stderr)
        print("先安装 third_party/linkerbot-hand-python（见 docs/spark-deployment.md）", file=sys.stderr)
        return EXIT_BAD_ARG

    from can_identity import resolve_hand
    try:
        can = resolve_hand(args.can, args.side)
        report = discover_hands(
            DiscoveryConfig(channels=(can,)),
            source=SocketCANDiscoverySource(),
        )
    except Exception as error:  # 发现阶段的错误类型较多，统一报告
        print(f"发现失败：{type(error).__name__}: {error}", file=sys.stderr)
        return EXIT_CONNECT

    if not report.candidates:
        print(f"{can} 上没有应答身份查询的手", file=sys.stderr)
        return EXIT_CONNECT
    if len(report.candidates) > 1:
        print(f"{can} 上有 {len(report.candidates)} 只手，脚本只处理单只", file=sys.stderr)
        return EXIT_BAD_ARG
    candidate = report.candidates[0]
    if candidate.wire_protocol is not TransportKind.CAN:
        print(f"{can} 判定为 {candidate.wire_protocol}，本脚本只验证经典 CAN", file=sys.stderr)
        return EXIT_BAD_ARG

    side = None if args.side == "auto" else HandSide(args.side)
    hand = candidate.create_hand_device(side=side)
    try:
        hand.open()
        info = hand.get_device_info(timeout=args.timeout)
        print(f"身份：{_describe(info)}")

        start = hand.get_angles(timeout=args.timeout)
        print(f"起始关节角 raw：{_format(start.raw)}")

        faults = hand.get_faults(timeout=args.timeout)
        print(f"故障字节：{_format(faults.raw)}")

        if not args.close_test:
            print("只读完成；未下发任何动作指令")
            return EXIT_OK

        target = args.percent if args.percent is not None else 10.0
        print(f"{args.countdown:.0f} s 后将各轴移动到 {target:g}%，Ctrl+C 可中断")
        _countdown(args.countdown)
        hand.set_percent_angles([target] * len(start.raw))
        time.sleep(args.hold)
        closed = hand.get_angles(timeout=args.timeout)
        print(f"到位读数 raw：{_format(closed.raw)}")

        restore = list(start.percent)
        if any(value is None for value in restore):
            print("起始角缺少百分比表示，跳过自动恢复；请人工确认手指位置", file=sys.stderr)
            return EXIT_MOTION
        print("恢复起始角度")
        hand.set_percent_angles(restore)
        time.sleep(args.hold)
        restored = hand.get_angles(timeout=args.timeout)
        print(f"恢复后 raw：{_format(restored.raw)}")
        return EXIT_OK
    except KeyboardInterrupt:
        print("已中断；手会停在当前角度，必要时人工复位", file=sys.stderr)
        return EXIT_INTERRUPTED
    except TimeoutError as error:
        print(f"读取超时：{error}", file=sys.stderr)
        return EXIT_READ
    except Exception as error:
        print(f"通信或指令失败：{type(error).__name__}: {error}", file=sys.stderr)
        return EXIT_MOTION
    finally:
        try:
            hand.close()
        except Exception as error:
            print(f"关闭连接时出错：{type(error).__name__}: {error}", file=sys.stderr)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--can", default=DEFAULT_CAN, help=f"CAN 接口，默认 {DEFAULT_CAN}")
    parser.add_argument("--side", default="auto", choices=("auto", "left", "right"),
                        help="侧别；默认 auto 使用身份读取结果")
    parser.add_argument("--timeout", type=float, default=1.0, help="单次读取超时 s")
    parser.add_argument("--close-test", action="store_true", help="执行一次闭合→恢复测试")
    parser.add_argument("--percent", type=float, default=None, help="各轴绝对目标百分比，默认 10；屈曲轴越小越弯")
    parser.add_argument("--countdown", type=float, default=5.0, help="动作前倒计时 s")
    parser.add_argument("--hold", type=float, default=1.0, help="动作后等待稳定 s")
    args = parser.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    with runlog.session('hand_probe'):
        raise SystemExit(main())
