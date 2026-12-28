"""Offline tests for the read-only run viewer (synthetic records, no robot)."""
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

VIEWER = Path(__file__).resolve().parents[1] / "viewer"
sys.path.insert(0, str(VIEWER))

import runs as runs_mod  # noqa: E402
import server as server_mod  # noqa: E402


def _write_jsonl(path, records):
    with open(path, "a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def _tcp(x, y, z):
    return [[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, z], [0, 0, 0, 1]]


@pytest.fixture
def collection(tmp_path):
    root = tmp_path / "results"
    root.mkdir()
    live = root / "live-run"
    live.mkdir()
    _write_jsonl(live / "cells.jsonl", [
        {"cell": 1, "t": 1.0, "code": "print(1)", "output": "1", "error": None,
         "calls": [{"name": "state", "args": {}, "result": {}, "s": 0.01}],
         "step_before": 0, "step_after": 0, "turn": 1, "seconds": 0.1},
        {"cell": 2, "t": 3.0, "code": "robot.look()", "output": "", "error": None,
         "calls": [], "step_before": 0, "step_after": 0, "turn": 2, "seconds": 0.2},
    ])
    _write_jsonl(live / "events.jsonl", [
        {"t": 0.5, "kind": "reply", "turn": 1, "text": "inspect", "seconds": 0.4},
        {"t": 2.5, "kind": "reply", "turn": 2, "text": "look", "seconds": 0.3},
    ])
    _write_jsonl(live / "states.jsonl", [
        {"T_base_tcp": _tcp(0.3, 0.1, 0.25), "gripper_percent": [100] * 6, "read_only": True},
        {"T_base_tcp": _tcp(0.35, 0.1, 0.25), "gripper_percent": [100] * 6, "read_only": True},
    ])
    (live / "prompt.md").write_text("# card\n\nInspect the scene.\n", encoding="utf-8")
    (live / "pictures").mkdir()
    (live / "pictures" / "001_start_over_shoulder.jpg").write_bytes(b"\xff\xd8fake")
    (live / "pictures" / "002_look.jpg").write_bytes(b"\xff\xd8fake")
    (live / "frames").mkdir()
    (live / "frames" / "cell002_over_shoulder.jpg").write_bytes(b"\xff\xd8fake")

    sealed = root / "sealed-run"
    sealed.mkdir()
    _write_jsonl(sealed / "cells.jsonl", [{"cell": 1, "t": 1.0, "code": "x", "turn": 1}])
    (sealed / "result.json").write_text(json.dumps(
        {"task": "pick", "bench": "linkerbot_a7", "success": True, "end": "finish",
         "turns": 1, "cells": 1, "step": 5, "step_limit": 600, "seconds": 12.3,
         "errors": [], "tokens": {"total": 100}}), encoding="utf-8")

    stale = root / "stale-run"
    stale.mkdir()
    _write_jsonl(stale / "cells.jsonl", [{"cell": 1, "t": 1.0, "code": "x"}])
    old = time.time() - 3600
    os.utime(stale / "cells.jsonl", (old, old))

    (root / "not-a-run").mkdir()
    return root


def test_discover_and_status(collection):
    found = runs_mod.discover([collection])
    ids = {r["id"] for r in found}
    assert ids == {"live-run", "sealed-run", "stale-run"}
    by_id = {r["id"]: r["dir"] for r in found}
    assert runs_mod.status(by_id["live-run"]) == "running"
    assert runs_mod.status(by_id["sealed-run"]) == "sealed"
    assert runs_mod.status(by_id["stale-run"]) == "stale"


def test_jsonl_incremental(collection):
    tail = runs_mod.JsonlTail(collection / "live-run" / "cells.jsonl")
    assert tail.count() == 2
    assert len(tail.lines(1)) == 1
    _write_jsonl(collection / "live-run" / "cells.jsonl", [{"cell": 3, "t": 5.0}])
    assert tail.count() == 3
    new = tail.lines(2)
    assert len(new) == 1 and new[0]["cell"] == 3


def test_jsonl_truncation_reread(collection):
    path = collection / "live-run" / "events.jsonl"
    tail = runs_mod.JsonlTail(path)
    assert tail.count() == 2
    path.write_text(json.dumps({"t": 9.0, "kind": "reply"}) + "\n", encoding="utf-8")
    assert tail.count() == 1
    assert tail.lines(0)[0]["t"] == 9.0


def test_summary_and_detail(collection):
    reg = runs_mod.Registry([collection])
    live = reg.get("live-run")
    s = live.summary()
    assert s["status"] == "running" and s["cells"] == 2 and s["turns"] == 2
    assert s["task"] == "Inspect the scene."
    sealed = reg.get("sealed-run").summary()
    assert sealed["success"] is True and sealed["step"] == 5 and sealed["seconds"] == 12.3
    detail = reg.get("sealed-run").detail()
    assert detail["result"]["end"] == "finish"
    assert reg.get("nope") is None


def test_pictures_and_frames(collection):
    run = runs_mod.Run("live-run", collection / "live-run")
    pics = run.pictures()
    assert [p["number"] for p in pics] == [1, 2]
    assert pics[0]["file"] == "pictures/001_start_over_shoulder.jpg"
    assert run.frames() == ["frames/cell002_over_shoulder.jpg"]


def test_safe_file_confined(collection):
    run = runs_mod.Run("live-run", collection / "live-run")
    assert run.safe_file("pictures/002_look.jpg") is not None
    assert run.safe_file("../sealed-run/result.json") is None
    assert run.safe_file("/etc/passwd") is None
    assert run.safe_file("pictures/../../sealed-run/result.json") is None
    assert run.safe_file("missing.jpg") is None
    outside = collection / "outside.txt"
    outside.write_text("x", encoding="utf-8")
    link = collection / "live-run" / "link.txt"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlink not permitted on this platform")
    assert run.safe_file("link.txt") is None


@pytest.fixture
def http(collection):
    server_mod.ViewerHandler.registry = runs_mod.Registry([collection])
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server_mod.ViewerHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield base
    httpd.shutdown()
    httpd.server_close()


def _get(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return r.status, r.read()


def _code(url):
    try:
        status, _ = _get(url)
        return status
    except urllib.error.HTTPError as e:
        return e.code


def test_http_api(http):
    status, body = _get(http + "/api/runs")
    assert status == 200
    ids = {r["id"] for r in json.loads(body)}
    assert {"live-run", "sealed-run"} <= ids

    status, body = _get(http + "/api/run/live-run/cells?after=1")
    items = json.loads(body)["items"]
    assert len(items) == 1 and items[0]["cell"] == 2

    status, body = _get(http + "/api/run/live-run/states?after=0")
    assert len(json.loads(body)["items"]) == 2

    status, body = _get(http + "/api/run/live-run/pictures")
    assert len(json.loads(body)["pictures"]) == 2

    assert _code(http + "/api/run/live-run/transcript") == 404  # running
    status, body = _get(http + "/api/run/sealed-run")
    assert json.loads(body)["result"]["success"] is True

    status, body = _get(http + "/api/run/live-run/file?path=pictures/002_look.jpg")
    assert status == 200 and body == b"\xff\xd8fake"
    assert _code(http + "/api/run/live-run/file?path=../sealed-run/result.json") == 403
    assert _code(http + "/api/run/nope") == 404
    assert _code(http + "/") == 200
    assert _code(http + "/static/app.js") == 200


def test_http_read_only(http):
    req = urllib.request.Request(http + "/api/runs", data=b"{}", method="POST")
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(req, timeout=10)
    assert exc.value.code == 405