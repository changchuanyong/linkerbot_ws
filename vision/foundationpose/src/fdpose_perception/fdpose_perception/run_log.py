"""Run an application with a bounded console log and an isolated scratch directory."""

import argparse
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from uuid import uuid4


PROJECT_ROOT = Path(__file__).resolve().parents[3]
MAX_LOG_BYTES = 512 * 1024
KEEP_LOGS = 1000
LOG_NAME = re.compile(r"\d{20}-(?:pose|yolo|run)-[a-f0-9]{32}\.log")
TRIMMED = b"[Earlier output omitted]\n"


def _append(log, chunk):
    if log.tell() + len(chunk) > MAX_LOG_BYTES:
        log.seek(max(0, log.tell() - MAX_LOG_BYTES // 2))
        tail = log.read()
        log.seek(0)
        log.write(TRIMMED + tail)
        log.truncate()
    log.write(chunk)
    log.flush()


def _prune(directory):
    logs = sorted(
        path
        for path in directory.iterdir()
        if LOG_NAME.fullmatch(path.name) and not path.is_symlink() and path.is_file()
    )
    for path in logs[:-KEEP_LOGS]:
        path.unlink(missing_ok=True)


def _run(command, env, log):
    with subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=os.name == "posix",
    ) as child:

        def forward(signum, _frame):
            try:
                if os.name == "posix":
                    os.killpg(child.pid, signum)
                else:
                    child.terminate()
            except ProcessLookupError:
                pass

        previous = {sig: signal.signal(sig, forward) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            console_available = True
            while chunk := child.stdout.read1(65536):
                _append(log, chunk)
                if console_available:
                    try:
                        sys.stdout.buffer.write(chunk)
                        sys.stdout.buffer.flush()
                    except BrokenPipeError:
                        console_available = False
                        forward(signal.SIGINT, None)
            status = child.wait()
            return status if status >= 0 else 128 - status
        except BaseException:
            forward(signal.SIGTERM, None)
            try:
                child.wait(timeout=8)
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    forward(signal.SIGKILL, None)
                else:
                    child.kill()
            raise
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def run_logged(command, directory, label):
    directory.mkdir(parents=True, exist_ok=True)
    token = uuid4().hex
    staging = directory / f".{label}-{token}.partial"
    status = 1
    try:
        with staging.open("x+b") as log, TemporaryDirectory(prefix="fdpose-") as scratch:
            env = dict(os.environ, FDPOSE_RUN_TMP=scratch)
            env.setdefault("ROS_LOG_DIR", str(Path(scratch) / "ros"))
            try:
                status = _run(command, env, log)
            except OSError as exc:
                _append(log, f"{exc}\n".encode("utf-8"))
                print(exc, file=sys.stderr)
            finally:
                _append(log, f"\n[exit {status}]\n".encode("ascii"))
    finally:
        if staging.is_file():
            final = directory / f"{time.time_ns():020}-{label}-{token}.log"
            staging.replace(final)
            _prune(directory)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", choices=("pose", "yolo", "run"), default="run")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("expected a command after --")
    return run_logged(command, PROJECT_ROOT / "var/log", args.label)


if __name__ == "__main__":
    raise SystemExit(main())
