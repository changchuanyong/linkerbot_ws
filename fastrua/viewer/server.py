#!/usr/bin/env python3
"""Read-only web viewer for Fast-RUA run records (stdlib only, no framework).

    python fastrua/viewer/server.py [--results-root DIR ...] [--port 5014] [--host 127.0.0.1]

Serves the run list, per-run timeline (cells/events/states), pictures and a
strictly confined file endpoint. GET/HEAD only; nothing is ever written and no
robot command is ever sent. Default bind is loopback; reach a remote Spark
viewer with: ssh -L 5014:127.0.0.1:5014 spark
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runs import Registry  # noqa: E402

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
STATIC = HERE / "static"
DEFAULT_ROOTS = (WORKSPACE / "third_party" / "Fast-RUA" / "harness" / "results",
                 WORKSPACE / "runs")


class ViewerHandler(BaseHTTPRequestHandler):
    registry: Registry = None  # set by serve()
    server_version = "FastRUAViewer/1.0"

    def log_message(self, fmt, *args):
        sys.stderr.write("[viewer] %s %s\n" % (self.address_string(), fmt % args))

    # -- responses ---------------------------------------------------------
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

    # -- routing -----------------------------------------------------------
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        query = parse_qs(parsed.query)
        try:
            self._route(path, query)
        except BrokenPipeError:
            pass
        except Exception as exc:  # noqa: BLE001 - viewer must not die on one bad request
            self._error(500, f"{type(exc).__name__}: {exc}")

    def _route(self, path, query):
        if path in ("/", "/index.html"):
            return self._static("index.html")
        if path.startswith("/static/"):
            return self._static(path[len("/static/"):])
        if path == "/api/runs":
            return self._json([run.summary() for run in self.registry.runs()])
        if path.startswith("/api/run/"):
            parts = path[len("/api/run/"):].split("/")
            run = self.registry.get(parts[0])
            if run is None:
                return self._error(404, f"no run {parts[0]!r}")
            return self._run_route(run, parts[1:], query)
        self._error(404, "not found")

    def _run_route(self, run, parts, query):
        head = parts[0] if parts else ""
        if head == "":
            return self._json(run.detail())
        if head in ("cells", "events", "states"):
            after = _int_arg(query, "after", 0)
            return self._json({"after": after, "items": getattr(run, head)(after)})
        if head == "pictures":
            return self._json({"pictures": run.pictures(), "frames": run.frames()})
        if head == "transcript":
            data = None
            if (run.dir / "transcript.json").exists():
                from runs import read_json
                data = read_json(run.dir / "transcript.json")
            if data is None:
                return self._error(404, "transcript not written yet (episode still running?)")
            return self._json(data)
        if head == "audit":
            from runs import read_json
            data = read_json(run.dir / "controller-audit.json")
            if data is None:
                return self._error(404, "no controller audit")
            return self._json(data)
        if head == "file":
            rel = (query.get("path") or [""])[0]
            target = run.safe_file(rel)
            if target is None:
                return self._error(403, "path outside the run directory or not a file")
            ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            if target.suffix == ".py":
                ctype = "text/x-python; charset=utf-8"
            elif target.suffix in (".md", ".jsonl", ".txt"):
                ctype = "text/plain; charset=utf-8"
            elif target.suffix == ".json":
                ctype = "application/json; charset=utf-8"
            return self._send(200, target.read_bytes(), ctype)
        self._error(404, f"unknown run route {head!r}")

    def _static(self, rel):
        target = (STATIC / rel).resolve()
        try:
            target.relative_to(STATIC.resolve())
        except ValueError:
            return self._error(403, "outside static directory")
        if not target.is_file():
            return self._error(404, "not found")
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if target.suffix == ".js":
            ctype = "text/javascript; charset=utf-8"
        elif target.suffix == ".css":
            ctype = "text/css; charset=utf-8"
        elif target.suffix == ".html":
            ctype = "text/html; charset=utf-8"
        self._send(200, target.read_bytes(), ctype)

    def do_POST(self):
        self._error(405, "read-only viewer: GET/HEAD only")

    do_PUT = do_DELETE = do_PATCH = do_POST


def _int_arg(query, name, default):
    try:
        return max(0, int((query.get(name) or [str(default)])[0]))
    except ValueError:
        return default


def serve(roots, host="127.0.0.1", port=5014):
    ViewerHandler.registry = Registry(roots)
    httpd = ThreadingHTTPServer((host, port), ViewerHandler)
    print(f"[viewer] read-only on http://{host}:{port} ; roots: "
          + ", ".join(str(r) for r in roots), flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return httpd


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-root", action="append", type=Path, default=None,
                    help="run collection root (repeatable); default: upstream harness/results and runs/")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5014)
    args = ap.parse_args(argv)
    roots = args.results_root or [r for r in DEFAULT_ROOTS if r.is_dir()]
    if not roots:
        ap.error("no results roots exist; pass --results-root")
    serve(roots, args.host, args.port)


if __name__ == "__main__":
    main()