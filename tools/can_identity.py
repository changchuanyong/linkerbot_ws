#!/usr/bin/env python3
"""Resolve logical CAN roles to SocketCAN interfaces by device identity.

XCAN-USB adapters have no USB serial number, so interface names and USB port
paths are not stable.  This module identifies the device on each active classic
CAN interface instead:

* A7 arm: probe motor CAN ID 51 (right) / 61 (left) handshake.
* O6 hand: read the SDK identity response (model/side/serial).

Run directly to print the current mapping:

    python3 tools/can_identity.py
"""

from __future__ import annotations

import runlog

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Canonical logical roles.  Stable udev names are accepted as aliases, but the
# physical interface is always re-identified by CAN traffic.
ROLE_ALIASES = {
    "left_arm": "left_arm",
    "can_left_arm": "left_arm",
    "right_arm": "right_arm",
    "can_right_arm": "right_arm",
    "left_hand": "left_hand",
    "can_left_hand": "left_hand",
    "right_hand": "right_hand",
    "can_right_hand": "right_hand",
}
ARM_ROLES = {"left_arm", "right_arm"}
HAND_ROLES = {"left_hand", "right_hand"}

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

_CACHE: dict[tuple[str, ...], dict[str, "Target"]] = {}


class CanIdentityError(RuntimeError):
    """No unique interface matched the requested CAN role."""


@dataclass(frozen=True)
class Target:
    role: str
    interface: str
    serial: str | None = None
    model: str | None = None


def role_alias(value: str | None) -> str | None:
    if not isinstance(value, str):
        return None
    return ROLE_ALIASES.get(value.strip().lower())


def list_interfaces() -> tuple[str, ...]:
    """Return active classic CAN interfaces (UP, MTU 16) from iproute2."""
    try:
        completed = subprocess.run(
            ("ip", "-d", "-j", "link", "show", "type", "can"),
            check=True,
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        links = json.loads(completed.stdout)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as error:
        raise CanIdentityError(f"无法读取 CAN 接口列表: {error}") from error
    names = []
    for item in links:
        if not isinstance(item, dict):
            continue
        if item.get("link_type") != "can" or item.get("mtu") != 16:
            continue
        if "UP" not in (item.get("flags") or ()):
            continue
        name = item.get("ifname")
        if isinstance(name, str) and name:
            names.append(name)
    return tuple(sorted(names))


def _identity_enabled() -> bool:
    value = os.environ.get("LINKERBOT_CAN_IDENTITY", "1").strip().lower()
    return value not in ("0", "false", "no", "off")


def _arm_probe(interface: str, side: str, timeout_s: float) -> bool:
    # Import failures are configuration errors and must not look like "no device".
    from workspace_sdk import use_sdk

    use_sdk("arm")
    from linkerbot_arm._transport.can import ManagedCANDispatcher
    from linkerbot_arm.arm.a7.motor import A7Motor

    dispatcher = None
    try:
        dispatcher = ManagedCANDispatcher(interface, "socketcan", "a7", side)
        motor = A7Motor(61 if side == "left" else 51, dispatcher)
        return bool(motor.check_alive(timeout_s=timeout_s))
    except Exception:
        return False
    finally:
        if dispatcher is not None:
            try:
                dispatcher.stop()
            except Exception:
                pass


def _hand_probe(interface: str, timeout_s: float) -> list[tuple[str, str, str | None]]:
    # Import failures are configuration errors and must not look like "no hand".
    from workspace_sdk import use_sdk

    use_sdk("hand")
    from linkerbot_hand import (
        DiscoveryConfig,
        SocketCANDiscoverySource,
        TransportKind,
        discover_hands,
    )

    try:
        report = discover_hands(
            DiscoveryConfig(channels=(interface,), total_timeout_s=timeout_s),
            source=SocketCANDiscoverySource(),
        )
    except Exception:
        return []
    found = []
    for candidate in report.verified_candidates:
        if candidate.wire_protocol is not TransportKind.CAN:
            continue
        if getattr(candidate.identity, "model", None) != "O6":
            continue
        side = getattr(candidate.identity.side, "value", candidate.identity.side)
        if side not in ("left", "right"):
            continue
        found.append((str(side), str(candidate.identity.serial_number or ""),
                       str(candidate.identity.model or "")))
    return found


def identify(interfaces: tuple[str, ...] | None = None) -> dict[str, Target]:
    """Identify every active interface and return role -> Target."""
    names = tuple(interfaces) if interfaces is not None else list_interfaces()
    if not names:
        raise CanIdentityError("没有处于 UP 状态的经典 CAN 接口")
    cached = _CACHE.get(names)
    if cached is not None:
        return cached
    targets: dict[str, Target] = {}
    duplicates: list[str] = []
    for interface in names:
        arm_side = None
        for side in ("right", "left"):
            if _arm_probe(interface, side, 0.15):
                arm_side = side
                break
        if arm_side is not None:
            role = f"{arm_side}_arm"
            if role in targets:
                duplicates.append(f"{role}: {targets[role].interface}, {interface}")
            targets[role] = Target(role, interface)
            continue
        for side, serial, model in _hand_probe(interface, 2.0):
            role = f"{side}_hand"
            if role in targets:
                duplicates.append(f"{role}: {targets[role].interface}, {interface}")
            targets[role] = Target(role, interface, serial or None, model or None)
    if duplicates:
        raise CanIdentityError("多个接口识别为同一角色: " + "; ".join(duplicates))
    _CACHE[names] = targets
    return targets


def clear_cache() -> None:
    _CACHE.clear()


def resolve(name: str | None, *, role: str | None = None) -> str:
    """Resolve a logical role (or a legacy interface name with known role)."""
    name_role = role_alias(name)
    if role is not None:
        canonical = role_alias(role)
        if canonical is None:
            raise ValueError(f"未知 CAN 角色: {role!r}")
        if name_role is not None and name_role != canonical:
            raise ValueError(
                f"CAN 接口名 {name!r} 对应 {name_role}，与请求的 {canonical} 不一致"
            )
    else:
        canonical = name_role
    if canonical is None:
        if not name:
            raise ValueError("缺少 CAN 接口名或角色")
        return name
    if not _identity_enabled():
        return name or canonical
    targets = identify()
    target = targets.get(canonical)
    if target is None:
        found = ", ".join(f"{key}={value.interface}" for key, value in sorted(targets.items()))
        raise CanIdentityError(
            f"未识别到 {canonical} 对应的 CAN 接口；当前识别结果: {found or '无'}"
        )
    return target.interface


def resolve_arm(name: str | None, side: str) -> str:
    return resolve(name, role=f"{side}_arm")


def resolve_hand(name: str | None, side: str) -> str:
    if side == "auto":
        role = role_alias(name)
        if role not in HAND_ROLES:
            if role is None:
                return name
            raise ValueError(f"未知 CAN 角色: {role!r}")
        return resolve(None, role=role)
    return resolve(name, role=f"{side}_hand")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="按 CAN 设备身份解析接口")
    parser.add_argument("--role", choices=sorted(ROLE_ALIASES))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        targets = identify()
        if args.role:
            canonical = role_alias(args.role)
            target = targets.get(canonical)
            if target is None:
                raise CanIdentityError(f"未识别到 {canonical}")
            if args.json:
                print(json.dumps(target.__dict__, ensure_ascii=False))
            else:
                print(target.interface)
            return 0
        if args.json:
            print(json.dumps({
                role: {
                    "interface": target.interface,
                    "serial": target.serial,
                    "model": target.model,
                }
                for role, target in sorted(targets.items())
            }, ensure_ascii=False, indent=2))
        else:
            for role, target in sorted(targets.items()):
                detail = f" serial={target.serial}" if target.serial else ""
                print(f"{role:11s} -> {target.interface}{detail}")
        return 0
    except (CanIdentityError, ValueError) as error:
        print(f"[can] {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    with runlog.session('can_identity'):
        raise SystemExit(main())
