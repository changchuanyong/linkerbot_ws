from __future__ import annotations

import io
import json
from pathlib import Path
import subprocess
import sys

import pytest

from linkerbot_log import begin_grasp, event, session
from linkerbot_log.quota import Quota
from linkerbot_log.reader import export_csv, read_tlog
from linkerbot_log.trajectory import (
    ARM_JOINTS_COMMAND,
    ARM_JOINTS_FEEDBACK,
    HAND_COMMAND,
)


def records(run_dir):
    return [
        json.loads(line)
        for path in sorted(run_dir.glob("events-*.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def test_session_records_events_console_and_unchanged_output(tmp_path, capsys):
    with session("demo", route="dynamic", argv=["demo", "--x"], root=tmp_path) as active:
        print("hello", end="")
        event("motion.finish", segment="lift", ok=True)
    output = capsys.readouterr().out
    assert output == "hello"
    run = next((tmp_path / "runs").iterdir())
    assert json.loads((run / "run.json").read_text(encoding="utf-8"))["route"] == "dynamic"
    console = "".join(
        path.read_text(encoding="utf-8").split("\0", 1)[0]
        for path in sorted(run.glob("console-*.log"))
    )
    assert console == "hello"
    assert [item["event"] for item in records(run)][:2] == ["session.start", "motion.finish"]
    assert (run / "ended").is_file()


def test_exception_is_logged_and_unchanged(tmp_path):
    with pytest.raises(ValueError):
        with session("demo", root=tmp_path):
            raise ValueError("bad")
    run = next((tmp_path / "runs").iterdir())
    error = [item for item in records(run) if item["event"] == "error"][0]
    assert error["message"] == "ValueError: bad"
    assert "ValueError: bad" in error["data"]["traceback"]


def test_trajectory_separates_commands_and_feedback(tmp_path):
    with session("demo", root=tmp_path) as active:
        attempt = begin_grasp("dynamic", plan={"stage": "approach", "waypoints": [[0] * 7]})
        attempt.stage("approach", side="left")
        attempt.arm_command([0.1] * 7, label="approach", side="left")
        attempt.hand_command([10.0] * 6, label="close", side="left")
        attempt.arm_feedback([0.09] * 7, label="approach", side="left")
        attempt.finish("ok")
    run = next((tmp_path / "runs").iterdir())
    trace = next(run.rglob("execution.tlog"))
    found = list(read_tlog(trace))
    assert [item["kind"] for item in found] == [
        "stage", "arm_joints_command", "hand_command", "arm_joints_feedback", "note"
    ]
    assert found[1]["values"] == [0.1] * 7
    assert found[3]["values"] == [0.09] * 7
    assert (trace.parent / "result.json").is_file()
    csv_path = tmp_path / "trace.csv"
    assert export_csv(trace, csv_path) == 5
    assert "arm_joints_command" in csv_path.read_text(encoding="utf-8")


def test_trace_survives_process_death(tmp_path):
    script = (
        "import sys; sys.path.insert(0, %r);"
        "from linkerbot_log import session, begin_grasp;"
        "s = session('crash', root=%r); s.__enter__();"
        "a = begin_grasp('dynamic');"
        "a.arm_command([1.0]*7, label='sent');"
        "a._mm.flush(); import os; os._exit(7)"
    ) % (str(Path(__file__).resolve().parents[2] / "src"), str(tmp_path))
    result = subprocess.run([sys.executable, "-c", script])
    assert result.returncode == 7
    trace = next(tmp_path.rglob("execution.tlog"))
    assert [item["kind"] for item in read_tlog(trace)] == ["arm_joints_command"]
    assert not (trace.parent / "result.json").exists() or not (trace.parent / "result.json").read_text().strip("\0")


def test_quota_evicts_completed_console_before_trace(tmp_path):
    root = tmp_path
    quota = Quota(root, limit=1000)
    run = root / "runs" / "old"
    run.mkdir(parents=True)
    (run / "ended").write_text("ok\n")
    console = run / "console-000001.log"
    trace = run / "execution-000001.tlog"
    quota.allocate(console, 400, protect=set())
    quota.allocate(trace, 400, protect=set())
    assert quota.allocate(root / "runs" / "new" / "x", 400, protect=set())
    assert not console.exists()
    assert trace.exists()


def test_quota_is_shared_by_concurrent_processes(tmp_path):
    script = (
        "import sys; sys.path.insert(0, %r);"
        "from linkerbot_log.quota import Quota;"
        "q = Quota(%r, limit=1000);"
        "raise SystemExit(0 if q.allocate(%r, 600) else 3)"
    )
    source = str(Path(__file__).resolve().parents[2] / "src")
    commands = [
        [sys.executable, "-c", script % (source, str(tmp_path), str(tmp_path / name))]
        for name in ("one", "two")
    ]
    processes = [subprocess.Popen(command) for command in commands]
    statuses = [process.wait() for process in processes]
    assert sorted(statuses) == [0, 3]
    assert sum((tmp_path / name).stat().st_size for name in ("one", "two") if (tmp_path / name).exists()) == 600


def test_quota_does_not_evict_a_locked_run(tmp_path):
    from linkerbot_log._lock import FileLock

    quota = Quota(tmp_path, limit=1000)
    run = tmp_path / "runs" / "active"
    run.mkdir(parents=True)
    lock = FileLock(run / "lock")
    lock.acquire()
    try:
        quota.allocate(run / "console-000001.log", 900, protect=set())
        assert not quota.allocate(tmp_path / "runs" / "new" / "x", 200, protect=set())
        assert (run / "console-000001.log").exists()
    finally:
        lock.release()
