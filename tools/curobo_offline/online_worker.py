"""Persistent cuRobo planning worker for the fixed-station hardware path.

Run in the GPU venv: python -m curobo_offline.online_worker
JSON-lines over stdin/stdout; every diagnostic goes to stderr so library
prints can never corrupt the response protocol.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from .curobo_backend import CuroboBackend, CuroboUnavailable
from .model import default_assets
from .types import Scenario, Segment, Trajectory
from .validator import validate_trajectory

RESAMPLE_STEP_CAP_RAD = 0.1


def resample(q: np.ndarray, max_step: float) -> np.ndarray:
    """Greedily thin a dense plan to bounded joint steps, keeping endpoints."""
    q = np.asarray(q, dtype=float)
    if len(q) < 2:
        return q
    indices = [0]
    for index in range(1, len(q) - 1):
        if float(np.max(np.abs(q[index] - q[indices[-1]]))) > max_step:
            indices.append(index - 1 if index - 1 > indices[-1] else index)
    last = len(q) - 1
    if float(np.max(np.abs(q[last] - q[indices[-1]]))) > max_step:
        if last - 1 > indices[-1]:
            indices.append(last - 1)
    indices.append(last)
    kept = q[indices]
    if float(np.max(np.abs(np.diff(kept, axis=0)))) > max_step + 1e-9:
        raise ValueError("raw plan step exceeds the resample bound; cannot thin safely")
    return kept


def plan_request(backend, request: dict) -> dict:
    start = np.asarray(request["start_joints"], dtype=float)
    if start.shape != (7,) or not np.isfinite(start).all():
        raise ValueError("start_joints must be seven finite values")
    bound = min(float(request.get("max_joint_step_rad", 0.25)), RESAMPLE_STEP_CAP_RAD)
    if not 0 < bound <= 0.25:
        raise ValueError("max_joint_step_rad must be in (0, 0.25]")
    segments = request["segments"]
    if not segments:
        raise ValueError("segments must not be empty")
    # The lift phase treats the pipe as attached to the TCP; begin_scenario
    # records the contact pose that attachment needs.
    backend.begin_scenario(Scenario(
        scenario_id="online", source="fixed", side=backend.side,
        tcp_offset_m=(0.0, 0.0, 0.0), start_joints=tuple(start),
        segments=tuple(
            Segment(segment["name"], tuple(float(v) for v in segment["target_pose_zyx"]))
            for segment in segments
        ),
    ))
    output = {}
    current = start
    total_time = 0.0
    for segment in segments:
        name = segment["name"]
        target = tuple(float(v) for v in segment["target_pose_zyx"])
        if len(target) != 6:
            raise ValueError(f"segment {name}: target_pose_zyx must have six values")
        trajectory, elapsed = backend.plan_segment(current, target, name)
        total_time += elapsed
        dense = trajectory.q
        kept = resample(dense, bound)
        tcp = np.asarray([backend.fk(row) for row in kept], dtype=float)
        thinned = Trajectory(kept, None, tuple(name for _ in kept), "curobo", target, tcp)
        metrics = validate_trajectory(
            thinned,
            target_pose_zyx=target,
            fk=backend.fk,
            collision_checker=backend.collision_checker,
            joint_limits=backend.joint_limits,
        )
        if not (metrics["ik_success"] and metrics["collision_free_complete_path"] is True):
            raise RuntimeError(
                f"segment {name} rejected by validation: "
                f"ik_success={metrics['ik_success']} "
                f"collision_free={metrics['collision_free_complete_path']}"
            )
        output[name] = {
            "q": kept.tolist(),
            "tcp_poses": tcp.tolist(),
            "metrics": {
                key: metrics[key]
                for key in (
                    "ik_success", "collision_free_complete_path", "position_error_m",
                    "rotation_error_rad", "min_non_contact_clearance_m",
                    "max_joint_step_rad", "collision_sample_count",
                )
            },
        }
        current = kept[-1]
    return {"ok": True, "segments": output, "planning_time_s": total_time,
            "warmup_time_s": backend.warmup_time_s}


def main() -> int:
    stdout = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        try:
            config = json.loads(sys.stdin.readline())
            backend = CuroboBackend(
                assets=default_assets(Path(config["repo_root"]).resolve(), side=config["side"]),
                tcp_offset_m=tuple(config["tcp_offset_m"]),
                device=config.get("device", "cuda"),
                side=config["side"],
            )
        except Exception as exc:
            stdout.write(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}) + "\n")
            stdout.flush()
            return 1
        stdout.write(json.dumps({"ok": True, "warmup_time_s": backend.warmup_time_s}) + "\n")
        stdout.flush()
        try:
            for line in sys.stdin:
                try:
                    request = json.loads(line)
                    op = request.get("op")
                    if op == "close":
                        break
                    if op == "ping":
                        answer = {"ok": True}
                    elif op == "plan":
                        answer = plan_request(backend, request)
                    else:
                        answer = {"ok": False, "error": f"unknown op {op!r}"}
                except Exception as exc:
                    answer = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                stdout.write(json.dumps(answer, allow_nan=False) + "\n")
                stdout.flush()
        finally:
            backend.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())