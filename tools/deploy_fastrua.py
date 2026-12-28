#!/usr/bin/env python3
"""Inject the workspace's Fast-RUA adapter into third_party/Fast-RUA.

The adapter source lives under fastrua/ (versioned here); the upstream checkout
is pinned and its core harness must stay pristine. Deployment copies the
adapter tree into the checkout and records a sha256 manifest for audit.

    python tools/deploy_fastrua.py            # inject (idempotent)
    python tools/deploy_fastrua.py --check    # verify pin, pristine core, hashes
    python tools/deploy_fastrua.py --remove   # delete injected files per manifest
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
ADAPTER = WORKSPACE / "fastrua"
UPSTREAM = WORKSPACE / "third_party" / "Fast-RUA"
MANIFEST_REL = "harness/src/rua_harness/real/linkerbot_a7/.deploy_manifest.json"
CORE_PATHS = (
    "harness/src/rua_harness/runtime",
    "harness/src/rua_harness/kernel",
    "harness/src/rua_harness/vision",
    "harness/src/rua_harness/benches",
    "harness/src/rua_harness/real/franka",
    "serving",
    "examples/eval/_common.sh",
)
TREES = ("harness", "examples")


def load_pin() -> dict:
    return json.loads((ADAPTER / "upstream.json").read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def upstream_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(UPSTREAM), "rev-parse", "--verify", "HEAD"], text=True
    ).strip()


def verify_pin(pin: dict) -> None:
    if not (UPSTREAM / ".git").exists():
        raise SystemExit("third_party/Fast-RUA missing; run tools/fetch_vendor_deps.py --with-fastrua")
    head = upstream_head()
    if head != pin["revision"]:
        raise SystemExit(f"upstream HEAD {head} != pinned {pin['revision']}; refusing to deploy")


def verify_core_pristine() -> None:
    out = subprocess.check_output(
        ["git", "-C", str(UPSTREAM), "status", "--porcelain", "--", *CORE_PATHS], text=True
    )
    if out.strip():
        raise SystemExit("upstream core harness has local modifications; refusing to deploy:\n" + out)


def injected_files() -> list[Path]:
    files = []
    for tree in TREES:
        src = ADAPTER / tree
        if not src.is_dir():
            continue
        files.extend(p for p in src.rglob("*")
                     if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc")
    return files


def workspace_rev() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(WORKSPACE), "rev-parse", "--verify", "HEAD"], text=True
        ).strip()
    except subprocess.CalledProcessError:
        return "unknown"


def deploy() -> None:
    manifest = {"workspace_rev": workspace_rev(), "upstream_revision": upstream_head(), "files": {}}
    for src in injected_files():
        rel = src.relative_to(ADAPTER)
        dst = UPSTREAM / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        manifest["files"][str(rel).replace("\\", "/")] = sha256(src)
    (UPSTREAM / MANIFEST_REL).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"deployed {len(manifest['files'])} files into {UPSTREAM}")


def check() -> None:
    manifest_path = UPSTREAM / MANIFEST_REL
    if not manifest_path.is_file():
        raise SystemExit("no deploy manifest; run tools/deploy_fastrua.py first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    problems = []
    for rel, digest in manifest["files"].items():
        src = ADAPTER / rel
        dst = UPSTREAM / rel
        if not src.is_file():
            problems.append(f"source missing: {rel}")
        elif sha256(src) != digest:
            problems.append(f"source changed since deploy: {rel}")
        if not dst.is_file():
            problems.append(f"deployed file missing: {rel}")
        elif sha256(dst) != digest:
            problems.append(f"deployed file modified: {rel}")
    if problems:
        raise SystemExit("manifest check failed:\n" + "\n".join(problems))
    print(f"manifest OK: {len(manifest['files'])} files match")


def remove() -> None:
    manifest_path = UPSTREAM / MANIFEST_REL
    if not manifest_path.is_file():
        raise SystemExit("no deploy manifest; nothing to remove")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for rel in manifest["files"]:
        dst = UPSTREAM / rel
        if dst.is_file():
            dst.unlink()
    manifest_path.unlink()
    print(f"removed {len(manifest['files'])} injected files")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify pin, pristine core and hashes")
    mode.add_argument("--remove", action="store_true", help="delete injected files per manifest")
    args = ap.parse_args(argv)
    pin = load_pin()
    verify_pin(pin)
    verify_core_pristine()
    if args.check:
        check()
    elif args.remove:
        remove()
    else:
        deploy()
        check()
    return 0


if __name__ == "__main__":
    sys.exit(main())