#!/usr/bin/env python3
"""Run the A7/O6 DN110 rim-grasp sequence in MuJoCo and report the evidence."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = (
    ROOT / "third_party/xiaobing_code/a7_o6_robot_sim/mujoco/a7_o6_dn110.xml"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default=os.environ.get("A7_O6_MJCF", str(DEFAULT_MODEL)),
        help="Path to a7_o6_dn110.xml (or set A7_O6_MJCF)",
    )
    args = parser.parse_args()

    model_path = Path(args.model).expanduser().resolve()
    if not model_path.is_file():
        parser.error(f"MuJoCo model file does not exist: {model_path}")

    try:
        import mujoco  # noqa: F401
    except ImportError:
        print(
            "MuJoCo is not installed in this Python environment. "
            "Install it in the dedicated simulation environment.",
            file=sys.stderr,
        )
        return 2

    sys.path.insert(0, str(ROOT / "src/pipe_sorting"))
    from pipe_sorting.mujoco_grasp import SimBackend

    try:
        backend = SimBackend(model_path)
        for phase in ("prepare", "open_hand", "approach", "descend", "close_hand", "lift"):
            getattr(backend, phase)()
            print(f"{phase}: ok at t={backend.data.time:.2f}s", file=sys.stderr)
        evidence = backend.verify_lift()
    except (RuntimeError, ValueError) as error:
        print(f"Grasp sequence failed: {error}", file=sys.stderr)
        return 1

    print(json.dumps(evidence, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
