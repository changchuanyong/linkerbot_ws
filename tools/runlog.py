"""Tool-side entry to the shared logging package, rooted at this workspace."""

from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from linkerbot_log import (  # noqa: E402
    ARM_JOINTS_COMMAND,
    ARM_JOINTS_FEEDBACK,
    ARM_POSE_COMMAND,
    ARM_POSE_FEEDBACK,
    HAND_COMMAND,
    HAND_FEEDBACK,
    NOTE,
    STAGE,
    begin_grasp,
    current,
    event,
)
from linkerbot_log import session as _session  # noqa: E402

DEFAULT_ROOT = ROOT / "var" / "log"


def session(component, *, route=None, argv=None, root=None):
    if root is None and not os.environ.get("LINKERBOT_LOG_DIR"):
        root = DEFAULT_ROOT
    return _session(
        component,
        route=route,
        argv=argv,
        root=root,
    )
