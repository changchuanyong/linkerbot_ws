"""Offline test bootstrap: adapter source + workspace tools on sys.path.

When third_party/Fast-RUA is checked out but the adapter has not been deployed
into it, the upstream regular package would shadow our namespace package and
hide real/linkerbot_a7; in that case only the workspace source path is used.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORKSPACE = ROOT.parent

paths = [ROOT / "harness" / "src", WORKSPACE / "tools"]
upstream_src = WORKSPACE / "third_party" / "Fast-RUA" / "harness" / "src"
if (upstream_src / "rua_harness" / "real" / "linkerbot_a7").is_dir():
    paths.append(upstream_src)

for path in paths:
    if path.is_dir() and str(path) not in sys.path:
        sys.path.insert(0, str(path))