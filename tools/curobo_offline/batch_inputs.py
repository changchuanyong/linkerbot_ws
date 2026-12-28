"""Data and sampling for the offline A7/O6 batch search."""

from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .model import HAND_MOUNTS

STAGES = ("pre", "grasp", "lift")
# Match plan_pipe_grasp.flange_to_palm_transform for sampled palm poses.
LEFT_MOUNT = ((-0.0225000147, 0., -0.0685), (np.pi, 0., -np.pi / 2))


def hand_mount(side):
    return LEFT_MOUNT if side == "left" else HAND_MOUNTS[side]


def vector(values, shape, label):
    result = np.asarray(values, dtype=float)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"{label} must be finite and have shape {shape}")
    return result


def transform(values, label):
    matrix = vector(values, (4, 4), label)
    rotation = matrix[:3, :3]
    if (not np.allclose(matrix[3], [0, 0, 0, 1]) or
        not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or
        not np.isclose(np.linalg.det(rotation), 1., atol=1e-6)):
        raise ValueError(f"{label} must be a rigid transform")
    return matrix


@dataclass(frozen=True)
class BatchInput:
    side: str
    tcp: np.ndarray
    seed: np.ndarray
    ids: list[str]
    targets: np.ndarray
    object_pose: np.ndarray | None
    bounds: np.ndarray | None
    belt_center: np.ndarray | None
    belt_dims: np.ndarray | None

    @classmethod
    def read(cls, path: Path):
        data = json.loads(path.read_text(encoding="utf-8"))
        side = data["side"]
        if side not in ("left", "right"):
            raise ValueError("side must be left or right")
        ids = [row["id"] for row in data["candidates"]]
        if not ids or len(set(ids)) != len(ids) or any(not isinstance(i, str) or not i for i in ids):
            raise ValueError("candidates must have unique, nonempty string IDs")
        targets = np.array([[transform(row[stage], f"{row['id']}/{stage}") for row in data["candidates"]]
                            for stage in STAGES])
        scene = data.get("scene")
        if scene is None:
            world = (None, None, None, None)
        else:
            bounds = vector(scene["object_bounds_m"], (2, 3), "object_bounds_m")
            dims = vector(scene["belt_dims_m"], (3,), "belt_dims_m")
            if not np.all(bounds[1] > bounds[0]) or not np.all(dims > 0):
                raise ValueError("object and belt must have positive dimensions")
            world = (transform(scene["object_pose"], "object_pose"), bounds,
                     vector(scene["belt_center_m"], (3,), "belt_center_m"), dims)
        return cls(side, vector(data["tcp_offset_m"], (3,), "tcp_offset_m"),
                   vector(data["start_joints"], (7,), "start_joints"), ids, targets, *world)


@dataclass(frozen=True)
class Variants:
    parents: np.ndarray
    params: np.ndarray  # distance in m, approach azimuth and wrist roll in deg
    targets: np.ndarray


def sample(data, parents, params):
    if not len(parents):
        return Variants(np.empty(0, dtype=int), np.empty((0, 3)), np.empty((3, 0, 4, 4)))
    parents = np.asarray(parents, dtype=int)
    params = np.asarray(params, dtype=float)
    pre, grasp, lift = data.targets[:, parents].copy()
    direction = pre[:, :3, 3] - grasp[:, :3, 3]
    norm = np.linalg.norm(direction, axis=1)
    if np.any(norm < 1e-9):
        raise ValueError("sampling requires a nonzero original approach vector")
    direction /= norm[:, None]
    distance, azimuth, roll = params.T
    approach = Rotation.from_rotvec(np.deg2rad(azimuth)[:, None] * [0, 0, 1]).apply(direction)
    wrist_rotation = Rotation.from_rotvec(np.deg2rad(roll)[:, None] * direction).as_matrix()
    xyz, rpy = hand_mount(data.side)
    flange_to_palm = np.eye(4)
    flange_to_palm[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    flange_to_palm[:3, 3] = np.array(xyz) - data.tcp
    palm = grasp @ flange_to_palm
    palm[:, :3, :3] = wrist_rotation @ palm[:, :3, :3]
    rotated = palm @ np.linalg.inv(flange_to_palm)
    pre = rotated.copy()
    pre[:, :3, 3] += distance[:, None] * approach
    lifted = rotated.copy()
    lifted[:, :3, 3] += lift[:, :3, 3] - grasp[:, :3, 3]
    return Variants(parents, params, np.stack((pre, rotated, lifted)))


def coarse(data, anchors, distances, azimuths, rolls):
    choices = list(product(distances, azimuths, rolls))
    return sample(data, np.repeat(anchors, len(choices)), choices * len(anchors))


def refine(data, variants, clearance, keep, step):
    # Keep one of the best pregrasp variants per parent. Rank only endpoints
    # which cleared the same geometry policy used by the final screen.
    selected = {}
    for idx in sorted(clearance, key=clearance.get, reverse=True):
        selected.setdefault(int(variants.parents[idx]), idx)
    existing = {(int(i), *np.round(p, 8)) for i, p in zip(variants.parents, variants.params, strict=True)}
    parents, values = [], []
    delta = list(product((-.025, 0, .025), (-15, 0, 15), (-6, 0, 6)))
    for idx in list(selected.values())[:keep]:
        parent = int(variants.parents[idx])
        for change in delta:
            p = np.round(variants.params[idx] + change, 8)
            key = (parent, *p)
            if p[0] > 0 and key not in existing:
                parents.append(parent)
                values.append(p)
                existing.add(key)
    return sample(data, parents[::step], values[::step])
