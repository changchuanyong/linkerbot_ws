"""Small data types shared by the offline planning tools."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Segment:
    name: str
    target_pose_zyx: tuple[float, float, float, float, float, float]


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    source: str
    side: str
    tcp_offset_m: tuple[float, float, float]
    start_joints: tuple[float, ...]
    segments: tuple[Segment, ...]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Trajectory:
    q: np.ndarray
    time_s: np.ndarray | None
    stages: tuple[str, ...]
    backend: str
    target_pose_zyx: tuple[float, ...] | None = None
    tcp_poses: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.q = np.asarray(self.q, dtype=float)
        if self.q.ndim != 2 or self.q.shape[1] != 7 or len(self.q) == 0:
            raise ValueError("trajectory q must have shape [T, 7] with T > 0")
        if self.time_s is not None:
            self.time_s = np.asarray(self.time_s, dtype=float).reshape(-1)
            if len(self.time_s) != len(self.q) or not np.isfinite(self.time_s).all():
                raise ValueError("trajectory time_s must have one finite value per q sample")
            if np.any(np.diff(self.time_s) < 0):
                raise ValueError("trajectory time_s must be nondecreasing")
        if len(self.stages) != len(self.q):
            raise ValueError("trajectory stages must have one value per q sample")
        if self.tcp_poses is not None:
            self.tcp_poses = np.asarray(self.tcp_poses, dtype=float)
            if self.tcp_poses.shape != (len(self.q), 6) or not np.isfinite(self.tcp_poses).all():
                raise ValueError("trajectory tcp_poses must have shape [T, 6]")

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "q": self.q.tolist(),
            "time_s": None if self.time_s is None else self.time_s.tolist(),
            "stages": list(self.stages),
            "target_pose_zyx": None if self.target_pose_zyx is None else list(self.target_pose_zyx),
            "tcp_poses": None if self.tcp_poses is None else self.tcp_poses.tolist(),
            "metadata": self.metadata,
        }
