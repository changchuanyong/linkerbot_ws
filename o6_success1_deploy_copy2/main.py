#!/usr/bin/env python3
"""用固定手势和逐关节电流触发的位置保持控制 O6 抓握与松开。"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

from keyboard import KeyboardController

ROOT = Path(__file__).resolve().parent
CHANNELS = ("thumb_flex", "thumb_yaw", "index", "middle", "ring", "pinky")


def position6(values: list[float], name: str) -> list[float]:
    """校验六路 SDK 位置百分比，顺序为拇指屈曲、侧摆、食、中、无、小指。"""
    if not isinstance(values, list) or len(values) != 6:
        raise ValueError(f"{name} 必须是六路位置")
    try:
        positions = [float(value) for value in values]
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} 必须是六路数字") from error
    if any(not math.isfinite(value) or not 0 <= value <= 100 for value in positions):
        raise ValueError(f"{name} 必须在 [0,100] 内")
    return positions


def load_gestures(path: Path) -> tuple[list[float], list[float]]:
    """读取六路固定手势；SDK 位置 0=屈曲、100=伸展。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    pregrasp = position6(data["pregrasp_sdk"], "pregrasp_sdk")
    release = position6(data["release_sdk"], "release_sdk")
    if any(close >= opened for close, opened in zip(pregrasp, release)):
        raise ValueError("每路预抓握姿态必须比松开姿态更屈曲（SDK 数值更小）")
    return pregrasp, release


def validate_thresholds(values: list[float]) -> list[float]:
    """校验六路软件停止阈值，单位为 SDK 电流 raw 计数。"""
    if len(values) != 6 or any(not math.isfinite(value) or not 0 < value <= 255 for value in values):
        raise ValueError("--current-thresholds 必须是六个 (0,255] 内的有限 raw 计数")
    return [float(value) for value in values]


class CurrentHold:
    """抓握期间逐关节确认持续过阈值，再锁存实测位置。"""

    def __init__(self, thresholds: list[float], trigger_samples: int = 2,
                 stall_samples: int = 3, stall_error: float = 0.8) -> None:
        """设置电流与停滞判据；位置单位为 SDK 百分点。"""
        self.thresholds = validate_thresholds(thresholds)
        if type(trigger_samples) is not int or not 1 <= trigger_samples <= 20:
            raise ValueError("--trigger-samples 必须是 1～20 的整数")
        if type(stall_samples) is not int or not 0 <= stall_samples <= 20:
            raise ValueError("--stall-samples 必须是 0～20 的整数")
        if not math.isfinite(stall_error) or stall_error < 0 or stall_error > 100:
            raise ValueError("--stall-error 必须在 [0,100] 内")
        self.trigger_samples = trigger_samples
        self.stall_samples = stall_samples
        self.stall_error = float(stall_error)
        self.latched = [False] * 6
        self.hold_positions = [0.0] * 6
        self.above_counts = [0] * 6
        self.stall_counts = [0] * 6
        self.last_positions = [None] * 6

    def apply(self, command: list[float], measured: list[float],
              currents: list[float], g: int) -> list[float]:
        """用实测位置替换已触发关节的命令；g=0 放行张开并解除锁存。"""
        if not g:
            self.latched = [False] * 6
            self.above_counts = [0] * 6
            self.stall_counts = [0] * 6
            self.last_positions = [None] * 6
            return command.copy()
        result = command.copy()
        for channel in range(6):
            self.above_counts[channel] = (
                self.above_counts[channel] + 1
                if abs(currents[channel]) >= self.thresholds[channel] else 0
            )
            previous = self.last_positions[channel]
            stopped = (previous is not None and abs(measured[channel] - previous) < 0.1
                       and command[channel] < measured[channel] - self.stall_error)
            self.stall_counts[channel] = self.stall_counts[channel] + 1 if stopped else 0
            self.last_positions[channel] = measured[channel]
            if (not self.latched[channel]
                    and self.above_counts[channel] >= self.trigger_samples
                    and self.stall_counts[channel] >= self.stall_samples):
                self.latched[channel] = True
                self.hold_positions[channel] = measured[channel]
            if self.latched[channel]:
                result[channel] = self.hold_positions[channel]
        return result


def read_angles(hand, timeout: float) -> list[float]:
    """读取六路 SDK 位置百分比，拒绝无效和缺失通道。"""
    sample = hand.get_angles(timeout=timeout)
    if not sample.meta.valid or len(sample.percent) != 6 or any(
        value is None for value in sample.percent
    ):
        raise RuntimeError("SDK 未返回有效的六路角度")
    try:
        return position6(list(sample.percent), "SDK 角度")
    except ValueError as error:
        raise RuntimeError("SDK 角度超出 0～100 或含非有限值") from error


def read_currents(hand, timeout: float) -> list[float]:
    """读取六路 SDK 原始电流供逐关节停止判断，不进行物理单位换算。"""
    sample = hand.get_currents(timeout=timeout)
    if not sample.meta.valid or len(sample.raw) != 6 or any(value is None for value in sample.raw):
        raise RuntimeError("SDK 未返回有效的六路电流")
    currents = [float(value) for value in sample.raw]
    if any(not math.isfinite(value) for value in currents):
        raise RuntimeError("SDK 电流含非有限值")
    return currents


def limit_step(command: list[float], target: list[float], speed: float, dt: float) -> list[float]:
    """按 SDK 百分比每秒限速，从上一命令向六路固定手势推进。"""
    distance = speed * dt
    return [max(target_value, value - distance) if value > target_value else
            min(target_value, value + distance)
            for value, target_value in zip(command, target)]


def status_interval(status_hz: float) -> float | None:
    """把状态打印频率转换成间隔；0 表示关闭周期状态行。"""
    if not math.isfinite(status_hz) or status_hz < 0:
        raise ValueError("--status-hz 必须是非负有限数")
    return None if status_hz == 0 else 1.0 / status_hz


class StatusDisplay:
    """在交互终端原位刷新状态，同时让触发事件单独成行。"""

    def __init__(self, stream) -> None:
        """保存输出流并记录当前是否有未换行的状态行。"""
        self.stream = stream
        self.interactive = stream.isatty()
        self.visible = False

    def show(self, message: str) -> None:
        """交互终端覆盖上一条状态；重定向输出时逐行记录。"""
        if self.interactive:
            self.stream.write(f"\r\x1b[2K{message}")
            self.stream.flush()
            self.visible = True
        else:
            print(message, file=self.stream, flush=True)

    def event(self, message: str) -> None:
        """先结束当前状态行，再打印关节触发事件。"""
        self.finish()
        print(message, file=self.stream, flush=True)

    def finish(self) -> None:
        """退出或打印事件前给未结束的状态行换行。"""
        if self.visible:
            self.stream.write("\n")
            self.stream.flush()
            self.visible = False


def run_controller(hand, pregrasp: list[float], release: list[float],
                   thresholds: list[float], control_hz: float, speed: float,
                   timeout: float, log_path: Path | None = None,
                   trigger_samples: int = 2, stall_samples: int = 3,
                   stall_error: float = 0.8, status_hz: float = 10.0) -> None:
    """每周期读取电流并控制固定手势；可记录触发前后逐帧 SDK 数值。"""
    command = read_angles(hand, timeout)
    hold = CurrentHold(thresholds, trigger_samples, stall_samples, stall_error)
    keyboard = KeyboardController()
    keyboard.start()
    interval = 1.0 / control_hz
    previous_time = time.monotonic()
    start_time = previous_time
    print_interval = status_interval(status_hz)
    last_status = previous_time - print_interval if print_interval is not None else previous_time
    log_stream = None
    writer = None
    display = StatusDisplay(sys.stdout)
    print("g=0 松开，g=1 预抓握；Space/回车/g 切换，q 退出。", flush=True)
    try:
        if log_path is not None:
            log_stream = log_path.open("x", newline="", encoding="utf-8")
            writer = csv.writer(log_stream)
            header = ["elapsed_s", "dt_s", "g"]
            for prefix in ("position_sdk", "current_raw", "previous_command_sdk",
                           "proposed_sdk", "command_sdk", "triggered", "latched"):
                header.extend(f"{prefix}_{channel}" for channel in CHANNELS)
            writer.writerow(header)
        while not keyboard.quit:
            loop_start = time.monotonic()
            dt = min(max(loop_start - previous_time, 0), 0.1)
            previous_time = loop_start
            measured = read_angles(hand, timeout)
            currents = read_currents(hand, timeout)
            g = int(keyboard.grasp)
            target = pregrasp if g else release
            previous_command = command.copy()
            proposed = limit_step(command, target, speed, dt)
            newly_latched = [not locked for locked in hold.latched]
            command = hold.apply(proposed, measured, currents, g)
            triggered = [index for index in range(6) if newly_latched[index] and hold.latched[index]]
            if triggered:
                details = [(CHANNELS[index], currents[index], measured[index],
                            previous_command[index]) for index in triggered]
                display.event(f"电流达到阈值：{details}；依次为关节、电流raw、实测位置、上一命令。")
            hand.set_percent_angles(command)
            if writer is not None:
                writer.writerow([loop_start - start_time, dt, g, *measured, *currents,
                                 *previous_command, *proposed, *command,
                                 *[int(index in triggered) for index in range(6)],
                                 *[int(value) for value in hold.latched]])
                log_stream.flush()
            now = time.monotonic()
            if print_interval is not None and now - last_status >= print_interval:
                current_values = [round(value) for value in currents]
                held_channels = [index for index, locked in enumerate(hold.latched) if locked]
                display.show(f"g={g} 电流raw={current_values} 锁存关节={held_channels}")
                last_status = now
            time.sleep(max(0, interval - (time.monotonic() - loop_start)))
    finally:
        display.finish()
        if log_stream is not None:
            log_stream.close()
        keyboard.stop()


def build_parser() -> argparse.ArgumentParser:
    """构造固定手势、逐关节软件阈值和通信参数的命令行入口。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", choices=("left", "right"), default="right")
    parser.add_argument("--can-interface", default="can0")
    parser.add_argument("--interface-type", default="socketcan")
    parser.add_argument("--gestures", type=Path, default=ROOT / "gestures.json")
    parser.add_argument("--current-thresholds", "--current-limits", dest="current_thresholds",
                        nargs=6, type=float, metavar="RAW",
                        help="六路软件位置保持阈值 raw；--current-limits 为旧命令兼容别名，不写 SDK 硬件限流")
    parser.add_argument("--control-hz", type=float, default=50.0)
    parser.add_argument("--status-hz", type=float, default=10.0,
                        help="终端状态行打印频率，默认 10 Hz；0 关闭周期状态行")
    parser.add_argument("--speed", type=float, default=40.0, help="位置命令最大变化率，SDK 百分比/秒")
    parser.add_argument("--timeout", type=float, default=0.5, help="每次 SDK 读取的超时秒数")
    parser.add_argument("--dry-run", action="store_true", help="只读位置和电流，不下发任何动作或电流限值")
    parser.add_argument("--log-csv", type=Path, default=None,
                        help="可选逐周期诊断日志；已有文件拒绝覆盖")
    parser.add_argument("--trigger-samples", type=int, default=2,
                        help="每路连续越电流阈值多少帧才满足电流条件，默认 2")
    parser.add_argument("--stall-samples", type=int, default=3,
                        help="实测位置连续停滞多少帧才保持，默认 3；0 关闭停滞判断")
    parser.add_argument("--stall-error", type=float, default=0.8,
                        help="命令比实测更闭合至少多少 SDK 百分点才算受阻，默认 0.8")
    return parser


def main(argv: list[str] | None = None) -> int:
    """校验手势和软件阈值，连接 O6 并运行键盘控制。"""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        pregrasp, release = load_gestures(args.gestures)
        for name in ("control_hz", "speed", "timeout"):
            value = getattr(args, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"--{name.replace('_', '-')} 必须是正数")
        status_interval(args.status_hz)
        if args.status_hz > args.control_hz:
            raise ValueError("--status-hz 不得高于 --control-hz")
        if not args.dry_run:
            if args.current_thresholds is None:
                raise ValueError("运动模式必须通过 --current-thresholds 提供六路已标定的 raw 电流阈值")
            validate_thresholds(args.current_thresholds)
            CurrentHold(args.current_thresholds, args.trigger_samples,
                        args.stall_samples, args.stall_error)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))

    if not args.dry_run:
        if not sys.stdin.isatty():
            parser.error("运动模式需要交互终端")
        print(f"预抓握 SDK 位置={pregrasp}；松开 SDK 位置={release}")
        print(f"软件位置保持阈值 raw={args.current_thresholds}；不会写入 SDK 硬件电流限值。")
        print(f"触发条件：电流连续 {args.trigger_samples} 帧越阈值，位置停滞 "
              f"{args.stall_samples} 帧，命令领先实测至少 {args.stall_error:g} 个百分点。")
        if input("确认手部固定、可紧急断电；输入 RUN 开始：").strip() != "RUN":
            print("未确认，未连接设备或发送命令。")
            return 0

    try:
        from linkerbot_hand import HandDevice
        from linkerbot_transport.can import CANTransport
    except ImportError as error:
        raise SystemExit("未找到新版 Linkerbot SDK（linkerbot-hand / linkerbot-transport）") from error

    hand = HandDevice(model="O6", side=args.side,
                      transport=CANTransport(args.can_interface, args.interface_type))
    try:
        hand.open()
        print(f"当前 SDK 位置={read_angles(hand, args.timeout)}", flush=True)
        if args.dry_run:
            print(f"当前电流 raw={read_currents(hand, args.timeout)}；未发送命令。", flush=True)
            return 0
        try:
            run_controller(hand, pregrasp, release, args.current_thresholds,
                           args.control_hz, args.speed, args.timeout, args.log_csv,
                           args.trigger_samples, args.stall_samples, args.stall_error,
                           args.status_hz)
        except KeyboardInterrupt:
            print("\n收到 Ctrl+C，退出控制。", flush=True)
    finally:
        hand.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
