"""Map the Fast-RUA binary gripper contract onto O6 finger percentages.

O6 semantics: 0% = fully flexed (closed), 100% = fully extended (open).
The model was trained on a parallel jaw, so v1 accepts only opening 0/1;
`width_m` reported to the model is a nominal stroke fraction, not a physical
caliper measurement, and `holding` is a heuristic (fingers stalled short of
the commanded flexion), to be confirmed visually with robot.look.
"""
from __future__ import annotations

import numpy as np

HOLD_MIN_M = 0.004  # mirrors ArmHost: empty-hand full close must not read as drop


def percent_for_opening(opening, config: dict, *, preset: str = "pipe") -> list[float]:
    value = float(opening)
    if value not in (0.0, 1.0):
        raise ValueError(
            "O6 gripper is binary in this adapter: opening must be 0 (close) or 1 (open); "
            f"got {opening!r}"
        )
    gripper = config["gripper"]
    if value == 1.0:
        target = gripper.get("open_percent", [100.0] * 6)
    elif preset == "generic":
        target = gripper.get("generic_close_percent", gripper["close_percent"])
    else:
        target = gripper["close_percent"]
    percent = np.asarray(target, dtype=float).reshape(6)
    if not np.isfinite(percent).all() or percent.min() < 0 or percent.max() > 100:
        raise ValueError(f"gripper preset {preset!r} must be six percentages in [0, 100]")
    return percent.tolist()


def opening_from_percent(percent) -> float:
    values = np.asarray(percent, dtype=float).reshape(6)
    return float(values.mean() / 100.0)


def width_from_opening(opening: float, nominal_stroke_m: float) -> float:
    return float(opening) * float(nominal_stroke_m)


def holding_from_close(reached_target: bool) -> bool:
    """close_o6-style feedback: fingers stalled before the target => holding."""
    return not bool(reached_target)