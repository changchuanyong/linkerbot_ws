"""Software floor and workspace box checked before any motor command."""
from __future__ import annotations

import numpy as np


class GuardRefused(RuntimeError):
    """A target or path point violates the table floor or workspace box."""


class TableGuard:
    def __init__(self, config: dict):
        guard = config.get("table_guard", {})
        box = config.get("workspace_box", {})
        self.enabled = bool(guard.get("enabled", True))
        self.table_z_m = float(guard.get("table_z_m", 0.0))
        self.clearance_m = float(guard.get("clearance_m", 0.005))
        self.tool_radius_m = float(guard.get("tool_radius_m", 0.09))
        self.box = {axis: (float(lo), float(hi)) for axis, (lo, hi) in box.items()}
        for axis in ("x", "y", "z"):
            if axis not in self.box:
                raise ValueError(f"workspace_box missing axis {axis!r}")
            lo, hi = self.box[axis]
            if not (np.isfinite([lo, hi]).all() and lo < hi):
                raise ValueError(f"workspace_box[{axis}] must be finite and lo < hi")

    def check_point(self, xyz, *, label: str = "target") -> None:
        if not self.enabled:
            return
        x, y, z = (float(v) for v in np.asarray(xyz, dtype=float).reshape(3))
        floor = self.table_z_m + self.clearance_m + self.tool_radius_m
        if z < floor:
            raise GuardRefused(
                f"{label} z={z:.4f} m below tool envelope floor {floor:.4f} m "
                f"(table {self.table_z_m:.4f} + clearance {self.clearance_m:.4f} "
                f"+ tool radius {self.tool_radius_m:.4f})"
            )
        for axis, value in (("x", x), ("y", y), ("z", z)):
            lo, hi = self.box[axis]
            if not lo <= value <= hi:
                raise GuardRefused(
                    f"{label} {axis}={value:.4f} m outside workspace box [{lo:.3f}, {hi:.3f}]"
                )

    def check_pose(self, T, *, label: str = "target") -> None:
        self.check_point(np.asarray(T, dtype=float)[:3, 3], label=label)

    def check_path(self, waypoints, *, label: str = "path") -> None:
        for index, T in enumerate(waypoints):
            self.check_pose(T, label=f"{label}[{index}]")

    def describe(self) -> str:
        box = ", ".join(f"{axis} [{lo:.3f}, {hi:.3f}]" for axis, (lo, hi) in self.box.items())
        return (
            f"table_z={self.table_z_m:.3f} m, clearance={self.clearance_m:.3f} m, "
            f"tool_radius={self.tool_radius_m:.3f} m, box: {box}"
            + ("" if self.enabled else " (DISABLED)")
        )