#!/usr/bin/env python3
"""Record repeated RGB-D pipe grasps without opening windows.

From the repository root: python run_conveyor.py
After each round, reset the same scene with a new random pipe position.
Pipes are horizontal, with broad randomized positions along and across the belt.
All rounds share one video in outputs; Ctrl+C finalizes the recording.
Use --grasp-cycles 6 for six rounds or --gui to open the viewer.
Targets and transport velocity come from visible RGB-D observations.
Additional options are forwarded to scripts/run_conveyor.py.
"""

import os
from pathlib import Path
import sys


def main():
    repo = Path(__file__).resolve().parent
    environment = repo.parent / ".venvs/linkerbot-mujoco"
    interpreter = environment / "bin/python"
    if interpreter.is_file() and Path(sys.prefix).resolve() != environment.resolve():
        print("[conveyor] Using the project's linker Python environment.", flush=True)
        os.execv(str(interpreter), [str(interpreter), str(Path(__file__).resolve()), *sys.argv[1:]])

    arguments = sys.argv[1:]
    # Set the rendering backend before importing MuJoCo. An EGL setting left
    # over from a headless run must not interfere with the interactive viewer.
    os.environ["MUJOCO_GL"] = "glfw" if "--gui" in arguments else "egl"
    os.chdir(repo)
    sys.argv = [
        str(repo / "scripts/run_conveyor.py"),
        "--pipe-orientation", "horizontal",
        *arguments,
    ]
    from scripts.run_conveyor import _main

    try:
        return _main()
    except KeyboardInterrupt:
        print("[conveyor] stopped; recording finalized", flush=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
