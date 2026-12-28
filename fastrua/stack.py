#!/usr/bin/env python3
"""One-command service stack control for the Fast-RUA LinkerBot cell.

    python3 fastrua/stack.py start|stop|status|restart [name ...] [--no-wait]

Default set: camera_driver sam3 vllm gateway viewer console (start in that
order, stop in reverse). robot_ui is a pre-existing resident service: shown in
status, managed only when named explicitly. Idempotent; start waits for health
(vLLM up to 600 s). Logs: runs/stack/<name>.log. Stdlib only; never touches CAN.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent  # fastrua/
WORKSPACE = HERE.parent
sys.path.insert(0, str(HERE / "console"))

import services as services_mod  # noqa: E402

DEFAULT_ORDER = ["camera_driver", "sam3", "vllm", "gateway", "viewer", "console"]
WAIT_S = {"vllm": 600.0}
DEFAULT_WAIT_S = 60.0


def build_stack(workspace: Path):
    log_dir = workspace / "runs" / "stack"
    stack = services_mod.build_services(workspace, log_dir=log_dir)
    python = sys.executable
    stack["viewer"] = services_mod.Service(
        "viewer", probe="http://127.0.0.1:5014/api/runs",
        pgrep="fastrua/viewer/server.py", log_dir=log_dir,
        start_argv=[python, str(workspace / "fastrua/viewer/server.py"), "--port", "5014"])
    stack["console"] = services_mod.Service(
        "console", probe="http://127.0.0.1:8801/api/state",
        pgrep="fastrua/console/server.py", log_dir=log_dir,
        start_argv=[python, str(workspace / "fastrua/console/server.py"), "--port", "8801"])
    return stack


def episode_active() -> bool:
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open("http://127.0.0.1:8801/api/episode", timeout=2) as r:
            return bool(json.loads(r.read()).get("active"))
    except Exception:
        return False


def wait_ok(svc, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if svc.state() == "ok":
            return True
        time.sleep(1.0)
    return svc.state() == "ok"


def cmd_status(stack, names):
    bad = 0
    for name in names:
        svc = stack[name]
        state = svc.state()
        if state != "ok":
            bad += 1
        print(f"{name:14s} {state:9s} pid={svc.pid or '-'}")
    return 1 if bad else 0


def cmd_start(stack, names, wait):
    failed = []
    for name in names:
        svc = stack[name]
        state = svc.state()
        if state == "ok":
            print(f"{name:14s} already ok, skip")
            continue
        print(f"{name:14s} starting ...", flush=True)
        svc.start()
        if wait:
            timeout = WAIT_S.get(name, DEFAULT_WAIT_S)
            if not wait_ok(svc, timeout):
                print(f"{name:14s} NOT healthy after {timeout:.0f}s; see runs/stack/{name}.log")
                failed.append(name)
                continue
        print(f"{name:14s} {svc.state()}")
    return 1 if failed else 0


def cmd_stop(stack, names):
    core = {"vllm", "gateway", "sam3"}
    if core & set(names) and episode_active():
        print("refusing: an episode is running; stop it first (console :8801 or stack.py stop console)")
        return 1
    for name in reversed(names):
        svc = stack[name]
        if svc.state() == "stopped":
            print(f"{name:14s} already stopped, skip")
            continue
        print(f"{name:14s} stopping ...", flush=True)
        svc.stop()
        print(f"{name:14s} {svc.state()}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["start", "stop", "status", "restart"])
    ap.add_argument("names", nargs="*", help="service names; default set excludes robot_ui")
    ap.add_argument("--no-wait", action="store_true", help="do not wait for health after start")
    ap.add_argument("--workspace", type=Path, default=WORKSPACE)
    args = ap.parse_args(argv)
    stack = build_stack(args.workspace)
    unknown = [n for n in args.names if n not in stack]
    if unknown:
        ap.error(f"unknown services: {unknown}; known: {sorted(stack)}")
    names = args.names or DEFAULT_ORDER
    if args.action == "status":
        return cmd_status(stack, sorted(stack))
    if args.action == "start":
        return cmd_start(stack, names, not args.no_wait)
    if args.action == "stop":
        return cmd_stop(stack, names)
    code = cmd_stop(stack, names)
    if code:
        return code
    return cmd_start(stack, names, not args.no_wait)


if __name__ == "__main__":
    sys.exit(main())