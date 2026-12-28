"""Offline tests for the stack control script (fake services, no processes)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

STACK = Path(__file__).resolve().parents[1] / "stack.py"
sys.path.insert(0, str(STACK.parent))
sys.path.insert(0, str(STACK.parent / "console"))

import stack as stack_mod  # noqa: E402


class FakeSvc:
    def __init__(self, name, state="stopped"):
        self.name = name
        self._state = state
        self.started = 0
        self.stopped = 0
        self.pid = None

    def state(self):
        return self._state

    def start(self):
        self.started += 1
        self._state = "ok"
        return {"pid": 1}

    def stop(self):
        self.stopped += 1
        self._state = "stopped"
        return {"stopped": True}


def _stack(states):
    return {name: FakeSvc(name, st) for name, st in states.items()}


def test_registry_and_default_order():
    stack = stack_mod.build_stack(Path("/ws"))
    assert set(stack) == {"vllm", "gateway", "sam3", "camera_driver", "robot_ui",
                          "viewer", "console"}
    assert "robot_ui" not in stack_mod.DEFAULT_ORDER
    assert stack_mod.DEFAULT_ORDER[0] == "camera_driver"
    assert stack_mod.DEFAULT_ORDER[-1] == "console"


def test_start_idempotent_and_waits():
    stack = _stack({"a": "ok", "b": "stopped"})
    assert stack_mod.cmd_start(stack, ["a", "b"], wait=True) == 0
    assert stack["a"].started == 0
    assert stack["b"].started == 1


def test_start_timeout_fails(monkeypatch):
    monkeypatch.setattr(stack_mod, "DEFAULT_WAIT_S", 0.5)
    svc = FakeSvc("slow", "starting")
    svc.state = lambda: "starting"
    assert stack_mod.cmd_start({"slow": svc}, ["slow"], wait=True) == 1
    assert svc.started == 1


def test_stop_refuses_while_episode_active(monkeypatch):
    monkeypatch.setattr(stack_mod, "episode_active", lambda: True)
    stack = _stack({"vllm": "ok", "viewer": "ok"})
    assert stack_mod.cmd_stop(stack, ["vllm", "viewer"]) == 1
    assert stack["vllm"].stopped == 0
    monkeypatch.setattr(stack_mod, "episode_active", lambda: False)
    assert stack_mod.cmd_stop(stack, ["vllm", "viewer"]) == 0
    assert stack["vllm"].stopped == 1


def test_stop_reverse_and_idempotent():
    stack = _stack({"a": "ok", "b": "stopped"})
    order = []
    for svc in stack.values():
        orig = svc.stop
        svc.stop = lambda orig=orig, name=svc.name: (order.append(name), orig())[1]
    assert stack_mod.cmd_stop(stack, ["a", "b"]) == 0
    assert order == ["a"]  # reversed: b skipped (stopped), a stopped


def test_status_exit_codes(capsys):
    assert stack_mod.cmd_status(_stack({"a": "ok"}), ["a"]) == 0
    assert stack_mod.cmd_status(_stack({"a": "ok", "b": "stopped"}), ["a", "b"]) == 1