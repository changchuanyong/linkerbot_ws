"""Client protocol tests against a fake GPU worker (no cuRobo/GPU needed)."""

import sys
import textwrap
from pathlib import Path

import pytest

from tools import curobo_online
from tools.curobo_online import CuroboOnlineClient, CuroboPlanError, CuroboUnavailable

FAKE_WORKER = textwrap.dedent("""
    import json, sys, time
    config = json.loads(sys.stdin.readline())
    mode = config.get("mode", "ok")
    if mode == "startup_fail":
        print(json.dumps({"ok": False, "error": "no GPU"}), flush=True)
        sys.exit(1)
    print(json.dumps({"ok": True, "warmup_time_s": 0.0}), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        op = request.get("op")
        if op == "close":
            break
        if mode == "exit_after_config":
            sys.exit(0)
        if op == "ping":
            print(json.dumps({"ok": True}), flush=True)
        elif op == "plan":
            if mode == "slow":
                time.sleep(2)
            if mode == "garbage":
                print("this is not json", flush=True)
            elif mode == "plan_fail":
                print(json.dumps({"ok": False, "error": "collision"}), flush=True)
            else:
                print(json.dumps({"ok": True, "segments": {
                    "approach": {"q": [[0.0] * 7], "tcp_poses": [[0.0] * 6], "metrics": {}}
                }}), flush=True)
""")


@pytest.fixture
def worker_env(tmp_path, monkeypatch):
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "fake_worker.py").write_text(FAKE_WORKER, encoding="utf-8")
    monkeypatch.setattr(curobo_online, "WORKER_MODULE", "fake_worker")

    def make(mode="ok", **kwargs):
        script = FAKE_WORKER.replace('config.get("mode", "ok")', repr(mode))
        (tmp_path / "tools" / "fake_worker.py").write_text(script, encoding="utf-8")
        return CuroboOnlineClient(
            side="right", tcp_offset_m=(0, 0, 0), repo_root=tmp_path,
            python=sys.executable, **kwargs,
        )

    return make


def test_plan_roundtrip_and_close(worker_env):
    client = worker_env()
    segments = client.plan([0.0] * 7, [("approach", (0.3, 0.1, 0.3, 0, 0, 0))], 0.25)
    assert segments["approach"]["q"] == [[0.0] * 7]
    assert client.ping() is True
    client.close()
    client.close()


def test_startup_failure_is_unavailable(worker_env):
    client = worker_env("startup_fail")
    with pytest.raises(CuroboUnavailable, match="no GPU"):
        client.plan([0.0] * 7, [("approach", (0, 0, 0, 0, 0, 0))])


def test_request_timeout(worker_env):
    client = worker_env("slow", request_timeout=0.3)
    with pytest.raises(CuroboPlanError, match="timed out"):
        client.plan([0.0] * 7, [("approach", (0, 0, 0, 0, 0, 0))])
    client.close()


def test_worker_exit_is_plan_error(worker_env):
    client = worker_env("exit_after_config")
    with pytest.raises(CuroboPlanError, match="exited"):
        client.plan([0.0] * 7, [("approach", (0, 0, 0, 0, 0, 0))])
    client.close()


def test_protocol_garbage_is_plan_error(worker_env):
    client = worker_env("garbage")
    with pytest.raises(CuroboPlanError, match="protocol"):
        client.plan([0.0] * 7, [("approach", (0, 0, 0, 0, 0, 0))])
    client.close()


def test_plan_failure_response(worker_env):
    client = worker_env("plan_fail")
    with pytest.raises(CuroboPlanError, match="collision"):
        client.plan([0.0] * 7, [("approach", (0, 0, 0, 0, 0, 0))])
    client.close()


def test_resolve_gpu_python_missing(tmp_path):
    with pytest.raises(CuroboUnavailable):
        curobo_online.resolve_gpu_python(tmp_path / "absent" / "python")


def test_resolve_gpu_python_env_override(tmp_path, monkeypatch):
    fake = tmp_path / "python"
    fake.write_text("", encoding="utf-8")
    monkeypatch.setenv("LINKERBOT_CUROBO_PY", str(fake))
    assert curobo_online.resolve_gpu_python() == fake
    assert curobo_online.resolve_gpu_python(fake) == fake