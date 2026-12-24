#!/usr/bin/env python3
"""独立硬件测试：读灵巧手 O6 序列号 + 扫描 A7 手臂 CAN 电机 ID。

单文件、零第三方依赖（仅 Python 标准库 + Linux SocketCAN），不需要 linkerbot SDK，
拷到机器人主机即可运行。全部指令为只读查询，不使能、不发运动指令。

协议（从 linkerbot SDK 源码提取，经典 CAN 标准帧，1 Mbit/s）：
* 手 O6：向 0x28（左）/0x27（右）发 C0/C1/C2/C4 查询；应答同 ID。
  C0 分片拼出产品码 LHO6-04.2-<SN>-<L/R>-...，C1/C2/C4 为 PCB/固件/机械版本。
* 臂 A7：向电机 ID（右 51-57 / 左 61-67）发一字节 0x01 握手读；
  同 ID 回帧首字节 0x01 即在线。

不校验手序列号（手会换），左右手按产品码里的 L/R 区分。
接口名不限（can0-4 或自定义稳定名均可），设备按 CAN 身份识别，与接口名无关。
DOWN 的接口自动按 1 Mbps 拉起（需要 root 或 sudo）。

用法
----
    # 先拉起 CAN 接口（经典 CAN，1 Mbit/s）：
    sudo ip link set can0 type can bitrate 1000000 && sudo ip link set can0 up

    python3 hw_check.py                  # 自动扫描全部 UP 的 CAN 接口
    python3 hw_check.py --can can2 --can can3 --json report.json

退出码：0 全部 PASS / 1 有 FAIL / 2 环境或参数错误 / 130 中断。
"""

from __future__ import annotations

import argparse
import json
import os
import select
import struct
import subprocess
import sys
import time

HAND_REQUEST_ID = {"left": 0x28, "right": 0x27}
ARM_MOTOR_IDS = {"right": tuple(range(51, 58)), "left": tuple(range(61, 68))}
ALL_MOTOR_IDS = ARM_MOTOR_IDS["right"] + ARM_MOTOR_IDS["left"]

HAND_COLLECT_S = 0.3
HAND_ROUNDS = 2
MOTOR_ATTEMPTS = 2

_CAN_EFF_FLAG = 0x80000000
_CAN_RTR_FLAG = 0x40000000
_CAN_ERR_FLAG = 0x20000000
_FRAME = struct.Struct("=IB3x8s")
# 掩码只比 11 位 ID：带 EFF/RTR/ERR 标志位的掩码在 Spark 内核 + pcan_usb 上收不到帧，
# 扩展帧/远程帧/错误帧改在 recv_frame 里按标志位剔除。
_FILTER_MASK = 0x7FF

_FRAGMENT_SIZE = 6
_SERIAL_OFFSETS = (0, 6, 12, 18)


class ProtocolError(ValueError):
    pass


def _serial_offset(marker: int) -> int:
    if 0 <= marker < len(_SERIAL_OFFSETS):
        return marker * _FRAGMENT_SIZE
    if marker in _SERIAL_OFFSETS:
        return marker
    raise ProtocolError(f"非法产品码分片 marker 0x{marker:02X}")


class ProductCodeAssembler:
    """拼接 C0 分片：marker→偏移，短于 6 字节或含 \\x00 的分片为终止片。"""

    def __init__(self) -> None:
        self.fragments: dict[int, bytes] = {}
        self._terminal: int | None = None

    def add(self, marker: int, payload: bytes) -> None:
        offset = _serial_offset(marker)
        if not 1 <= len(payload) <= _FRAGMENT_SIZE:
            raise ProtocolError("产品码分片载荷须为 1..6 字节")
        previous = self.fragments.get(offset)
        if previous is not None and previous != payload:
            raise ProtocolError(f"产品码分片冲突（偏移 {offset}）")
        self.fragments[offset] = payload
        if len(payload) < _FRAGMENT_SIZE or b"\x00" in payload:
            if self._terminal is None or offset < self._terminal:
                self._terminal = offset

    @property
    def complete(self) -> bool:
        offsets = tuple(o for o in _SERIAL_OFFSETS if o in self.fragments)
        if offsets == _SERIAL_OFFSETS:
            return True
        if self._terminal is None:
            return False
        expected = _SERIAL_OFFSETS[: self._terminal // _FRAGMENT_SIZE + 1]
        return offsets == expected

    def text(self) -> str:
        if not self.complete:
            raise ProtocolError("产品码分片不完整")
        data = b"".join(
            self.fragments[o] for o in _SERIAL_OFFSETS if o in self.fragments
        )
        return data.rstrip(b"\x00").decode("ascii")


def parse_product_code(code: str) -> dict:
    """LHO6-04.2-533-L-B-1-E → 型号/序列号/侧别。"""
    parts = tuple(p.strip() for p in code.strip().strip("\x00").split("-"))
    if len(parts) < 4 or any(not p for p in parts[:4]):
        raise ProtocolError(f"产品码不完整: {code!r}")
    if parts[0].upper() != "LHO6":
        raise ProtocolError(f"非 O6 产品码: {code!r}")
    side = {"L": "left", "R": "right"}.get(parts[3].upper())
    if side is None:
        raise ProtocolError(f"产品码侧别未知: {code!r}")
    return {"model": "O6", "serial": parts[2], "side": side, "product_code": code}


def parse_version(data: bytes) -> str | None:
    if len(data) != 4:
        return None
    return ".".join(str(b) for b in data[1:4])


def list_can_interfaces() -> tuple[tuple[str, bool], ...]:
    """全部经典 CAN 接口（iproute2，MTU 16）及是否 UP。接口名不限，按身份识别设备。"""
    completed = subprocess.run(
        ("ip", "-d", "-j", "link", "show", "type", "can"),
        check=True, capture_output=True, text=True, timeout=5.0,
    )
    found = []
    for item in json.loads(completed.stdout):
        if not isinstance(item, dict):
            continue
        if item.get("link_type") != "can" or item.get("mtu") != 16:
            continue
        name = item.get("ifname")
        if isinstance(name, str) and name:
            found.append((name, "UP" in (item.get("flags") or ())))
    return tuple(sorted(found))


def bring_up(interface: str) -> bool:
    prefix = [] if os.geteuid() == 0 else ["sudo"]
    for args in (
        ("link", "set", interface, "type", "can", "bitrate", "1000000"),
        ("link", "set", interface, "up"),
    ):
        try:
            subprocess.run(prefix + ["ip", *args], check=True,
                           capture_output=True, text=True, timeout=15.0)
        except (OSError, subprocess.SubprocessError) as exc:
            detail = getattr(exc, "stderr", "") or str(exc)
            print(f"拉起 {interface} 失败: {detail.strip()}", file=sys.stderr)
            return False
    return True


def open_can_socket(interface: str):
    import socket

    sock = socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
    try:
        ids = (*HAND_REQUEST_ID.values(), *ALL_MOTOR_IDS)
        filters = b"".join(struct.pack("=II", i, _FILTER_MASK) for i in ids)
        sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, filters)
        sock.bind((interface,))
    except Exception:
        sock.close()
        raise
    return sock


def send_frame(sock, can_id: int, data: bytes) -> None:
    sock.send(_FRAME.pack(can_id, len(data), data.ljust(8, b"\x00")))


def recv_frame(sock, deadline: float) -> tuple[int, bytes] | None:
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        ready, _, _ = select.select([sock], [], [], remaining)
        if not ready:
            return None
        raw = sock.recv(_FRAME.size)
        if len(raw) < _FRAME.size:
            continue
        can_id, dlc, data = _FRAME.unpack(raw)
        if can_id & (_CAN_EFF_FLAG | _CAN_RTR_FLAG | _CAN_ERR_FLAG):
            continue
        return can_id & 0x7FF, data[:dlc]


def drain(sock) -> None:
    while True:
        ready, _, _ = select.select([sock], [], [], 0)
        if not ready:
            return
        sock.recv(_FRAME.size)


def probe_hand(sock, request_id: int) -> dict | None:
    assembler = ProductCodeAssembler()
    versions: dict[int, str] = {}
    error = None
    for _ in range(HAND_ROUNDS):
        for opcode in (0xC0, 0xC1, 0xC2, 0xC4):
            send_frame(sock, request_id, bytes([opcode]))
            time.sleep(0.005)
        deadline = time.monotonic() + HAND_COLLECT_S
        while True:
            frame = recv_frame(sock, deadline)
            if frame is None:
                break
            can_id, data = frame
            if can_id != request_id or not data:
                continue
            opcode = data[0]
            try:
                if opcode == 0xC0 and len(data) >= 3:
                    assembler.add(data[1], data[2:])
                elif opcode in (0xC1, 0xC2, 0xC4):
                    version = parse_version(data)
                    if version is not None:
                        versions[opcode] = version
            except ProtocolError as exc:
                error = str(exc)
        if assembler.complete:
            break
    if not assembler.complete:
        return None
    if error is not None:
        print(f"  [手 0x{request_id:02X}] 身份应答异常: {error}", file=sys.stderr)
        return None
    try:
        info = parse_product_code(assembler.text())
    except (ProtocolError, UnicodeDecodeError) as exc:
        print(f"  [手 0x{request_id:02X}] {exc}", file=sys.stderr)
        return None
    info["firmware"] = versions.get(0xC2)
    info["pcb_version"] = versions.get(0xC1)
    return info


def scan_motors(sock, motor_ids, timeout_s: float) -> dict[int, str]:
    alive: dict[int, str] = {}
    for motor_id in motor_ids:
        for _ in range(MOTOR_ATTEMPTS):
            drain(sock)
            send_frame(sock, motor_id, b"\x01")
            deadline = time.monotonic() + timeout_s
            while True:
                frame = recv_frame(sock, deadline)
                if frame is None:
                    break
                can_id, data = frame
                if can_id == motor_id and len(data) >= 2 and data[0] == 0x01:
                    alive[motor_id] = data[1:].hex()
                    break
            if motor_id in alive:
                break
    return alive


def probe_interface(interface: str, timeout_s: float) -> dict:
    result = {"interface": interface, "error": None, "hands": [], "motors": {}}
    sock = None
    try:
        sock = open_can_socket(interface)
        for request_id in HAND_REQUEST_ID.values():
            info = probe_hand(sock, request_id)
            if info is not None:
                result["hands"].append(info)
        result["motors"] = scan_motors(sock, ALL_MOTOR_IDS, timeout_s)
    except OSError as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if sock is not None:
            sock.close()
    return result


def evaluate(results: list[dict]) -> list[dict]:
    checks: list[dict] = []

    def add(label: str, ok: bool, detail: str) -> None:
        checks.append({"label": label, "ok": ok, "detail": detail})

    for result in results:
        if result["error"]:
            add(f"{result['interface']} 接口可用", False, result["error"])

    for side in ("left", "right"):
        hands = [
            (r["interface"], h)
            for r in results
            for h in r["hands"]
            if h["side"] == side
        ]
        found = ", ".join(f"{iface}(SN={h['serial']})" for iface, h in hands) or "无"
        add(f"{side} 手检出唯一", len(hands) == 1, found)

        ids = ARM_MOTOR_IDS[side]
        arms = [r for r in results if any(i in r["motors"] for i in ids)]
        found = ", ".join(
            f"{r['interface']}({sorted(i for i in ids if i in r['motors'])})"
            for r in arms
        ) or "无"
        add(f"{side} 臂检出唯一", len(arms) == 1, found)
        if len(arms) == 1:
            missing = [i for i in ids if i not in arms[0]["motors"]]
            add(
                f"{side} 臂电机 {ids[0]}-{ids[-1]} 全在线",
                not missing,
                f"缺失 {missing}" if missing else f"7/7 @ {arms[0]['interface']}",
            )

    for result in results:
        sides = [
            s for s in ("left", "right")
            if any(i in result["motors"] for i in ARM_MOTOR_IDS[s])
        ]
        problems = []
        if len(sides) > 1:
            problems.append("左右臂电机同总线")
        if sides and result["hands"]:
            problems.append("手臂与手同总线")
        if len(result["hands"]) > 1:
            problems.append("左右手同总线")
        if problems:
            add(f"{result['interface']} 总线独立", False, "; ".join(problems))

    return checks


def print_result(result: dict) -> None:
    print(f"\n=== {result['interface']} ===")
    if result["error"]:
        print(f"  接口错误: {result['error']}")
        return
    for hand in result["hands"]:
        print(
            f"  手 O6 {hand['side']}: SN={hand['serial']} "
            f"固件={hand['firmware'] or '?'} 产品码={hand['product_code']}"
        )
    for motor_id, payload in sorted(result["motors"].items()):
        print(f"  电机 {motor_id}: 在线 handshake=01{payload}")
    if not result["hands"] and not result["motors"]:
        print("  未识别到任何设备")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--can", action="append", metavar="IFACE",
                        help="指定 CAN 接口，可重复；缺省自动枚举全部 UP 接口")
    parser.add_argument("--timeout", type=float, default=0.15,
                        help="电机单次应答超时 s，默认 0.15")
    parser.add_argument("--json", metavar="PATH", help="另存 JSON 报告")
    args = parser.parse_args(argv)

    import socket

    if not hasattr(socket, "PF_CAN"):
        print("本脚本依赖 Linux SocketCAN，请在机器人主机上运行", file=sys.stderr)
        return 2

    try:
        if args.can:
            interfaces = tuple(args.can)
        else:
            listed = list_can_interfaces()
            up = [name for name, is_up in listed if is_up]
            for name, is_up in listed:
                if is_up:
                    continue
                print(f"{name} 处于 DOWN，按 1 Mbps 拉起 ...", flush=True)
                if bring_up(name):
                    up.append(name)
            interfaces = tuple(sorted(up))
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        print(f"无法枚举 CAN 接口: {exc}；可用 --can 手动指定", file=sys.stderr)
        return 2
    if not interfaces:
        print("没有可用的经典 CAN 接口；手动拉起: sudo ip link set <iface> type can "
              "bitrate 1000000 && sudo ip link set <iface> up", file=sys.stderr)
        return 2

    print(f"扫描接口: {', '.join(interfaces)}（只读查询，不使能、不运动）")
    results = []
    try:
        for interface in interfaces:
            result = probe_interface(interface, args.timeout)
            results.append(result)
            print_result(result)
    except KeyboardInterrupt:
        print("\n已中断", file=sys.stderr)
        return 130

    checks = evaluate(results)
    print("\n=== 判定 ===")
    for check in checks:
        mark = "PASS" if check["ok"] else "FAIL"
        print(f"[{mark}] {check['label']}  ({check['detail']})")
    passed = all(check["ok"] for check in checks)
    print(f"\n总结: {'全部通过' if passed else '存在失败项'}")

    if args.json:
        report = {"interfaces": results, "checks": checks, "pass": passed}
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
        print(f"JSON 报告: {args.json}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
