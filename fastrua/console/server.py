#!/usr/bin/env python3
"""Read-write web console for the LinkerBot real-robot Fast-RUA cell.

    python fastrua/console/server.py [--port 8801] [--host 127.0.0.1]

Controls services (vLLM/gateway/SAM3/camera driver/robot_ui), episodes
(spawn/stop the eval script) and gated manual jog proxied to robot_ui.
Safety contract: operator-presence token + calibration validated for motion,
CAN interlock between robot_ui and episodes, E-STOP latch with explicit
release, three-stage episode stop, own audit log. Loopback bind by default;
reach it with: ssh -L 8801:127.0.0.1:8801 spark
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
for path in (HERE, WORKSPACE / "fastrua" / "viewer", WORKSPACE / "fastrua" / "harness" / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import interlock as interlock_mod  # noqa: E402
import manual as manual_mod  # noqa: E402
import services as services_mod  # noqa: E402
from runner import EpisodeRunner  # noqa: E402
from runs import Registry  # noqa: E402  (viewer record parsing, read-only reuse)
from rua_harness.real.linkerbot_a7.table_guard import GuardRefused as GuardError  # noqa: E402

STATIC = HERE / "static"


class Console:
    def __init__(self, args):
        self.workspace = Path(args.workspace)
        self.robot_config_path = Path(args.robot_config)
        self.services = services_mod.build_services(
            self.workspace, serve_python=args.serve_python,
            sam3_checkpoint=args.sam3_checkpoint, robot_ui_dir=args.robot_ui_dir,
            log_dir=self.workspace / "runs" / "console")
        self.runner = EpisodeRunner(
            self.workspace,
            # deployed copy: sources upstream _common.sh relative to its own root
            self.workspace / "third_party/Fast-RUA/examples/eval/eval_linkerbot_a7.sh",
            self.robot_config_path,
            [self.workspace / "third_party/Fast-RUA/harness/results", self.workspace / "runs"],
            env_file=self.workspace / "config/local/fastrua-env.sh",
            log_dir=self.workspace / "runs" / "console")
        self.interlock = interlock_mod.Interlock(self.robot_config, args.robot_ui_base)
        self.robot_ui_base = args.robot_ui_base
        self.registry = Registry([self.workspace / "third_party/Fast-RUA/harness/results",
                                  self.workspace / "runs"])
        self.audit_path = self.workspace / "runs" / "console" / "console-audit.jsonl"

    def robot_config(self):
        try:
            return json.loads(self.robot_config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def audit(self, op, detail=None):
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.audit_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.time(), "op": op, "detail": detail},
                               ensure_ascii=False) + "\n")


class Handler(BaseHTTPRequestHandler):
    console: Console = None
    server_version = "FastRUAConsole/1.0"

    def log_message(self, fmt, *args):
        sys.stderr.write("[console] %s %s\n" % (self.address_string(), fmt % args))

    def _send(self, code, body=b"", ctype="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, data, code=200):
        self._send(code, json.dumps(data, ensure_ascii=False).encode("utf-8"))

    def _error(self, code, message):
        self._json({"error": message}, code)

    def _body(self):
        # parse once: _token() and the route both read it; rfile is a stream
        if getattr(self, "_body_cache", None) is not None:
            return self._body_cache
        length = int(self.headers.get("Content-Length") or 0)
        body = {}
        if length:
            try:
                body = json.loads(self.rfile.read(length))
            except ValueError:
                body = {}
        self._body_cache = body
        return body

    def _token(self):
        return self.headers.get("X-Operator-Token") or self._body().get("token")

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        self._body_cache = None
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        query = parse_qs(parsed.query)
        try:
            self._get(path, query)
        except BrokenPipeError:
            pass
        except Exception as exc:  # noqa: BLE001
            self._error(500, f"{type(exc).__name__}: {exc}")

    def do_POST(self):
        self._body_cache = None
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        body = self._body()
        try:
            self._post(path, body)
        except BrokenPipeError:
            pass
        except (interlock_mod.GateError, manual_mod.ManualGate) as exc:
            self._error(exc.code, str(exc))
        except Exception as exc:  # noqa: BLE001
            self._error(500, f"{type(exc).__name__}: {exc}")

    def do_DELETE(self):
        if unquote(urlparse(self.path).path) == "/api/operator":
            self.console.interlock.set_operator(False)
            self.console.audit("operator_leave")
            return self._json({"operator_present": False})
        self._error(404, "not found")

    # -- GET ---------------------------------------------------------------
    def _get(self, path, query):
        c = self.console
        if path in ("/", "/index.html"):
            return self._static("index.html")
        if path.startswith("/static/"):
            return self._static(path[len("/static/"):])
        if path == "/api/state":
            c.runner.poll()
            state = c.interlock.state(c.runner)
            state["episode"] = c.runner.status()
            state["services"] = {name: svc.state() for name, svc in c.services.items()}
            state["calibration"] = (c.robot_config() or {}).get("calibration_review")
            return self._json(state)
        if path == "/api/services":
            return self._json({name: svc.state() for name, svc in c.services.items()})
        if path == "/api/episode":
            return self._json(c.runner.status())
        if path == "/api/manual/state":
            state = interlock_mod.robot_ui_state(c.robot_ui_base)
            if state is None:
                return self._error(503, "robot_ui unreachable")
            return self._json(state)
        if path == "/api/camera/stream":
            return self._camera_stream()
        if path == "/api/runs":
            return self._json([run.summary() for run in c.registry.runs()])
        if path.startswith("/api/run/"):
            parts = path[len("/api/run/"):].split("/")
            run = c.registry.get(parts[0])
            if run is None:
                return self._error(404, "no such run")
            if len(parts) == 1:
                return self._json(run.detail())
            head = parts[1]
            if head in ("cells", "events", "states"):
                after = int((query.get("after") or ["0"])[0])
                return self._json({"items": getattr(run, head)(after)})
            if head == "pictures":
                return self._json({"pictures": run.pictures(), "frames": run.frames()})
            if head == "file":
                target = run.safe_file((query.get("path") or [""])[0])
                if target is None:
                    return self._error(403, "outside run directory")
                return self._send(200, target.read_bytes(), "image/jpeg")
            return self._error(404, "unknown run route")
        self._error(404, "not found")

    def _camera_stream(self):
        url = self.console.robot_ui_base.rstrip("/") + "/api/camera/stream"
        try:
            upstream = urllib.request.urlopen(url, timeout=10)
        except Exception as exc:
            return self._error(503, f"robot_ui camera stream unreachable: {exc}")
        self.send_response(200)
        self.send_header("Content-Type", upstream.headers.get("Content-Type", "multipart/x-mixed-replace"))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            shutil.copyfileobj(upstream, self.wfile, 65536)
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            upstream.close()

    # -- POST --------------------------------------------------------------
    def _post(self, path, body):
        c = self.console
        il = c.interlock
        if path == "/api/operator":
            token = il.set_operator(bool(body.get("present")))
            c.audit("operator_present", {"present": bool(body.get("present"))})
            return self._json({"token": token, "operator_present": token is not None})
        if path == "/api/estop":
            result = il.estop(c.runner)
            c.audit("estop", result)
            return self._json(result)
        if path == "/api/estop/release":
            result = il.release(bool(body.get("confirm")))
            c.audit("estop_release", result)
            return self._json(result)
        if path.startswith("/api/services/"):
            parts = path[len("/api/services/"):].split("/")
            if len(parts) != 2 or parts[1] not in ("start", "stop"):
                return self._error(404, "unknown service route")
            name, action = parts
            svc = c.services.get(name)
            if svc is None:
                return self._error(404, f"no service {name!r}")
            if action == "stop" and svc.core and c.runner.active():
                return self._error(409, "episode running; stop it before stopping core services")
            try:
                result = svc.start() if action == "start" else svc.stop()
            except services_mod.Conflict as exc:
                return self._error(409, str(exc))
            c.audit(f"service_{action}", {"name": name, **result})
            return self._json(result)
        if path == "/api/episode":
            il.require_not_estopped()
            il.require_operator(self._token())
            allow_motion = bool(body.get("allow_motion"))
            if allow_motion:
                il.require_calibrated()
            try:
                il.episode_preflight(c.runner, bool(body.get("disconnect_confirm")))
            except interlock_mod.GateError as exc:
                return self._error(exc.code, str(exc))
            task = str(body.get("task") or "").strip()
            if allow_motion and not task:
                return self._error(400, "motion episode needs a task instruction")
            result = c.runner.start(task or "Inspect the camera and robot state without moving.",
                                    allow_motion)
            c.audit("episode_start", {"allow_motion": allow_motion, "task": task, **result})
            return self._json(result)
        if path == "/api/episode/stop":
            force = bool(body.get("force"))
            if force and not body.get("confirm"):
                return self._error(400, "SIGKILL skips cleanup (arm stays enabled, no audit); confirm=true required")
            result = c.runner.stop(force=force)
            c.audit("episode_stop", {"force": force, **result})
            return self._json(result)
        if path.startswith("/api/manual/hands/"):
            parts = path[len("/api/manual/hands/"):].split("/")
            if len(parts) != 3 or parts[1] != "preset":
                return self._error(404, "unknown hand route")
            return self._manual_gated(body, lambda: manual_mod.hand_preset(
                c.robot_ui_base, parts[0], parts[2]))
        if path.startswith("/api/manual/"):
            parts = path[len("/api/manual/"):].split("/")
            if len(parts) != 2:
                return self._error(404, "unknown manual route")
            device, action = parts
            state = interlock_mod.robot_ui_state(c.robot_ui_base) or {}
            dev_state = (state.get("devices") or {}).get(device)
            try:
                manual_mod.validate(device, action, body, dev_state, c.robot_config())
            except manual_mod.ManualGate as exc:
                return self._error(exc.code, str(exc))
            except GuardError as exc:
                return self._error(400, str(exc))
            return self._manual_gated(body, lambda: manual_mod.proxy(
                c.robot_ui_base, device, action, body))
        self._error(404, "not found")

    def _manual_gated(self, body, call):
        c = self.console
        il = c.interlock
        try:
            il.require_not_estopped()
            il.require_operator(self._token())
            il.require_calibrated()
            il.require_no_episode(c.runner)
        except interlock_mod.GateError as exc:
            return self._error(exc.code, str(exc))
        code, result = call()
        c.audit("manual", {"code": code, "request": {k: v for k, v in body.items() if k != "token"}})
        return self._json(result, code)

    def _static(self, rel):
        target = (STATIC / rel).resolve()
        try:
            target.relative_to(STATIC.resolve())
        except ValueError:
            return self._error(403, "outside static directory")
        if not target.is_file():
            return self._error(404, "not found")
        ctype = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                 ".css": "text/css; charset=utf-8"}.get(target.suffix, "application/octet-stream")
        self._send(200, target.read_bytes(), ctype)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace", type=Path, default=WORKSPACE)
    ap.add_argument("--robot-config", type=Path,
                    default=WORKSPACE / "third_party/Fast-RUA/harness/config/linkerbot_a7.local.json")
    ap.add_argument("--robot-ui-base", default="http://127.0.0.1:8000")
    ap.add_argument("--robot-ui-dir", default=None)
    ap.add_argument("--serve-python", default=None)
    ap.add_argument("--sam3-checkpoint", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8801)
    args = ap.parse_args(argv)
    Handler.console = Console(args)
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[console] on http://{args.host}:{args.port} (read-write; loopback + ssh tunnel)", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()