#!/usr/bin/env python3
"""Offline SDK versus CuRobo A/B planning comparison.

This tool never opens CAN, ROS, cameras or HardwareBackend. It runs two
independent planners on the same input and writes performance-analysis CSV or
JSON only when explicitly requested.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import random
import re
import subprocess
import tempfile
import time

import numpy as np

try:
    from curobo_offline.curobo_backend import CuroboBackend, CuroboUnavailable
    from curobo_offline.model import default_assets, scene_manifest
    from curobo_offline.sdk_backend import SdkBaseline, SdkFlowBaseline
    from curobo_offline.types import Scenario, Segment, Trajectory
    from curobo_offline.validator import validate_trajectory
except ModuleNotFoundError:  # imported as tools.curobo_ab during repository tests
    from tools.curobo_offline.curobo_backend import CuroboBackend, CuroboUnavailable
    from tools.curobo_offline.model import default_assets, scene_manifest
    from tools.curobo_offline.sdk_backend import SdkBaseline, SdkFlowBaseline
    from tools.curobo_offline.types import Scenario, Segment, Trajectory
    from tools.curobo_offline.validator import validate_trajectory


def _tuple(values, size, name):
    if not isinstance(values, (list, tuple)) or len(values) != size:
        raise ValueError(f"{name} must contain {size} numbers")
    return tuple(float(value) for value in values)


def load_scenarios(path: Path) -> list[Scenario]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    rows = data.get("scenarios", data if isinstance(data, list) else None)
    if not isinstance(rows, list) or not rows:
        raise ValueError("input JSON must contain a non-empty scenarios list")
    scenarios = []
    for row in rows:
        segments = tuple(
            Segment(str(segment["name"]), _tuple(segment["target_pose_zyx"], 6, "target_pose_zyx"))
            for segment in row["segments"]
        )
        scenarios.append(Scenario(
            scenario_id=str(row["scenario_id"]),
            source=str(row.get("source", "user")),
            side=str(row.get("side", "right")),
            tcp_offset_m=_tuple(row.get("tcp_offset_m", [0, 0, 0]), 3, "tcp_offset_m"),
            start_joints=_tuple(row["start_joints"], 7, "start_joints"),
            segments=segments,
            metadata=dict(row.get("metadata", {})),
        ))
    return scenarios


def _parse_vector(value, size: int, name: str) -> tuple[float, ...]:
    if isinstance(value, (list, tuple)):
        numbers = list(value)
    elif isinstance(value, str):
        text = value.strip()
        numbers = json.loads(text) if text.startswith("[") else [part for part in re.split(r"[,;\s]+", text) if part]
    else:
        numbers = []
    return _tuple(numbers, size, name)


def load_historical_csv(path: Path) -> tuple[list[Scenario], list[dict]]:
    """Load historical CSV rows with a 7-joint start and a target TCP pose."""
    scenarios = []
    skipped = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    for index, row in enumerate(rows):
        try:
            start_value = row.get("start_joints") or row.get("waypoints_rad")
            target_value = row.get("target_pose_zyx")
            if not start_value or not target_value:
                raise ValueError("missing start_joints and target_pose_zyx")
            start = _parse_vector(start_value, 7, "start_joints")
            target = _parse_vector(target_value, 6, "target_pose_zyx")
            offset = _parse_vector(row.get("tcp_offset_m") or "0,0,0", 3, "tcp_offset_m")
            side = str(row.get("side") or "right").strip() or "right"
            scenarios.append(Scenario(
                scenario_id=str(row.get("scenario_id") or f"historical:{path.stem}:{index}"),
                source=f"historical:{path}",
                side=side,
                tcp_offset_m=offset,
                start_joints=start,
                segments=(Segment("historical_target", target),),
                metadata={"source_index": index},
            ))
        except Exception as exc:
            skipped.append({"source": str(path), "index": index, "reason": str(exc)})
    return scenarios, skipped


def load_historical(path: Path) -> tuple[list[Scenario], list[dict]]:
    """Load historical records that contain enough state for offline planning."""
    if path.suffix.lower() == ".csv":
        return load_historical_csv(path)
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    rows = data.get("scenarios", data.get("results", data if isinstance(data, list) else []))
    if isinstance(data, dict) and "waypoints_rad" in data:
        rows = [data]
    scenarios = []
    skipped = []
    for index, row in enumerate(rows if isinstance(rows, list) else []):
        try:
            if "segments" in row and "start_joints" in row:
                scenario_row = dict(row)
                scenario_row.setdefault("scenario_id", f"historical:{path.stem}:{index}")
                scenarios.extend(load_scenarios_from_rows([scenario_row]))
                continue
            target = row.get("target_pose_zyx")
            waypoints = row.get("waypoints_rad")
            if waypoints is None and row.get("start_joints") is not None:
                waypoints = [row["start_joints"]]
            if target is None or not isinstance(waypoints, list) or not waypoints:
                raise ValueError("missing target_pose_zyx and start_joints/waypoints_rad")
            scenarios.append(Scenario(
                scenario_id=f"historical:{path.stem}:{index}",
                source=f"historical:{path}",
                side="right",
                tcp_offset_m=(0.0, 0.0, 0.0),
                start_joints=_tuple(waypoints[0], 7, "waypoints_rad[0]"),
                segments=(Segment("historical_target", _tuple(target, 6, "target_pose_zyx")),),
                metadata={"source_index": index},
            ))
        except Exception as exc:
            skipped.append({"source": str(path), "index": index, "reason": str(exc)})
    return scenarios, skipped


def load_scenarios_from_rows(rows) -> list[Scenario]:
    scenarios = []
    for row in rows:
        segments = tuple(
            Segment(str(segment["name"]), _tuple(segment["target_pose_zyx"], 6, "target_pose_zyx"))
            for segment in row["segments"]
        )
        scenarios.append(Scenario(
            scenario_id=str(row["scenario_id"]),
            source=str(row.get("source", "user")),
            side=str(row.get("side", "right")),
            tcp_offset_m=_tuple(row.get("tcp_offset_m", [0, 0, 0]), 3, "tcp_offset_m"),
            start_joints=_tuple(row["start_joints"], 7, "start_joints"),
            segments=segments,
            metadata=dict(row.get("metadata", {})),
        ))
    return scenarios


def add_random_scenarios(scenarios: list[Scenario], count: int, seed: int, position_sigma: float, rotation_sigma: float) -> list[Scenario]:
    if count <= 0:
        return scenarios
    rng = random.Random(seed)
    result = list(scenarios)
    for base in scenarios:
        for index in range(count):
            segments = []
            for segment in base.segments:
                pose = list(segment.target_pose_zyx)
                for axis in range(3):
                    pose[axis] += rng.gauss(0.0, position_sigma)
                for axis in range(3, 6):
                    pose[axis] += rng.gauss(0.0, rotation_sigma)
                segments.append(Segment(segment.name, tuple(pose)))
            result.append(Scenario(
                f"{base.scenario_id}:random:{index:04d}", "random", base.side,
                base.tcp_offset_m, base.start_joints, tuple(segments),
                {"base_scenario": base.scenario_id, "seed": seed},
            ))
    return result


def _merge_segments(segments: dict[str, Trajectory], backend: str) -> Trajectory:
    q = []
    times = []
    tcp_poses = []
    stages = []
    offset = 0.0
    have_time = all(plan.time_s is not None for plan in segments.values())
    have_tcp = all(plan.tcp_poses is not None for plan in segments.values())
    for index, (stage, plan) in enumerate(segments.items()):
        start = 0 if index == 0 or len(plan.q) == 1 else 1
        q.extend(plan.q[start:])
        stages.extend(plan.stages[start:])
        if have_tcp:
            tcp_poses.extend(plan.tcp_poses[start:].tolist())
        if have_time:
            local = plan.time_s[start:] - plan.time_s[0]
            times.extend((local + offset).tolist())
            offset = times[-1] if times else offset
    return Trajectory(
        np.asarray(q), np.asarray(times) if have_time else None, tuple(stages), backend,
        tcp_poses=np.asarray(tcp_poses) if have_tcp else None,
    )


def _add_tcp_samples(trajectory_json: dict, fk) -> dict:
    if trajectory_json.get("tcp_poses") is not None:
        trajectory_json["tcp_xyz"] = [list(map(float, pose[:3])) for pose in trajectory_json["tcp_poses"]]
    elif fk is not None:
        trajectory_json["tcp_xyz"] = [list(map(float, fk(row)[:3])) for row in trajectory_json["q"]]
    return trajectory_json


def _pair_category(sdk, curobo) -> str:
    a = sdk.get("collision_free_complete_path") is True
    b = curobo.get("collision_free_complete_path") is True
    if a and b:
        return "both_success"
    if a:
        return "sdk_only_success"
    if b:
        return "curobo_only_success"
    return "both_failed"


def _stats(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "mean": None, "median": None, "p95": None}
    return {
        "count": len(values),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
    }


def _backend_summary(rows: list[dict], total: int) -> dict:
    ik_success = sum(1 for row in rows if row.get("ik_success") is True)
    collision_free = sum(1 for row in rows if row.get("collision_free_complete_path") is True)
    planning = [row["planning_time_s"] for row in rows if row.get("planning_time_s") is not None]
    warmup = [row["warmup_time_s"] for row in rows if row.get("warmup_time_s") is not None]
    clearance = [row["min_non_contact_clearance_m"] for row in rows if row.get("min_non_contact_clearance_m") is not None]
    return {
        "ik_success_count": ik_success,
        "ik_success_rate": ik_success / total if total else None,
        "collision_free_complete_path_count": collision_free,
        "collision_free_complete_path_rate": collision_free / total if total else None,
        "planning_time_s": _stats(planning),
        "warmup_time_s": _stats(warmup),
        "min_non_contact_clearance_m": _stats(clearance),
    }


def _scenario_json(scenario: Scenario) -> dict:
    return {
        "scenario_id": scenario.scenario_id,
        "source": scenario.source,
        "side": scenario.side,
        "tcp_offset_m": list(scenario.tcp_offset_m),
        "start_joints": list(scenario.start_joints),
        "segments": [{"name": segment.name, "target_pose_zyx": list(segment.target_pose_zyx)} for segment in scenario.segments],
        "metadata": scenario.metadata,
    }


def _run_sdk_worker(args, scenarios: list[Scenario]) -> tuple[dict[str, dict], str | None]:
    if not args.sdk_python:
        return {}, None
    repo_root = Path(args.repo_root).resolve() if args.repo_root else Path.cwd().resolve()
    tool_root = Path(__file__).resolve().parent
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(str(path) for path in (
        tool_root,
        repo_root / "third_party" / "linkerbot-arm-python" / "src",
        repo_root / "third_party" / "linkerbot-transport" / "src",
        Path("/opt/ros/jazzy/lib/python3.12/site-packages"),
    ))
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix="-sdk-input.json", encoding="utf-8", delete=False) as handle:
            json.dump({"scenarios": [_scenario_json(scenario) for scenario in scenarios]}, handle, ensure_ascii=False)
            temp_path = Path(handle.name)
        command = [str(args.sdk_python), "-m", "curobo_offline.sdk_worker", "--input", str(temp_path), "--baseline", getattr(args, "baseline", "plan")]
        completed = subprocess.run(command, capture_output=True, text=True, env=env)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    if completed.returncode != 0:
        return {}, completed.stderr.strip() or completed.stdout.strip() or f"SDK worker exit {completed.returncode}"
    try:
        data = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        return {}, f"SDK worker returned invalid JSON: {exc}"
    return {row["scenario_id"]: row for row in data.get("scenarios", [])}, None


def run(args) -> dict:
    scenarios = load_scenarios(args.input)
    historical_skipped = []
    for historical in args.historical:
        loaded, skipped = load_historical(historical)
        scenarios.extend(loaded)
        historical_skipped.extend(skipped)
    scenarios = add_random_scenarios(scenarios, args.random_count, args.random_seed, args.random_position_sigma, args.random_rotation_sigma)
    if not scenarios:
        raise ValueError("at least one scenario is required")
    if any((row.side, row.tcp_offset_m) != (scenarios[0].side, scenarios[0].tcp_offset_m) for row in scenarios):
        raise ValueError("run separate A/B reports for each arm side and TCP offset")
    assets = default_assets(Path(args.repo_root).resolve() if args.repo_root else None, side=scenarios[0].side)
    report = {"schema": "curobo-offline-ab/v1", "scene": scene_manifest(assets), "scenarios": [], "summary": {"historical_skipped": historical_skipped}}
    pair_counts = {key: 0 for key in ("both_success", "sdk_only_success", "curobo_only_success", "both_failed")}
    sdk_rows, sdk_worker_error = _run_sdk_worker(args, scenarios)
    if args.sdk_python:
        sdk = None
        sdk_error = sdk_worker_error
    else:
        try:
            if getattr(args, "baseline", "plan") == "flow":
                sdk = SdkFlowBaseline(side=scenarios[0].side, tcp_offset_m=scenarios[0].tcp_offset_m)
            else:
                sdk = SdkBaseline(side=scenarios[0].side, tcp_offset_m=scenarios[0].tcp_offset_m)
        except Exception as exc:
            sdk = None
            sdk_error = f"{type(exc).__name__}: {exc}"
    curobo = None
    curobo_error = None
    if not args.skip_curobo:
        try:
            curobo = CuroboBackend(assets=assets, tcp_offset_m=scenarios[0].tcp_offset_m, device=args.device, side=scenarios[0].side)
        except CuroboUnavailable as exc:
            curobo_error = str(exc)
        except Exception as exc:
            curobo_error = f"{type(exc).__name__}: {exc}"
    for scenario in scenarios:
        row = {
            "scenario_id": scenario.scenario_id,
            "source": scenario.source,
            "side": scenario.side,
            "tcp_offset_m": list(scenario.tcp_offset_m),
            "segments": [
                {"name": segment.name, "target_pose_zyx": list(segment.target_pose_zyx)}
                for segment in scenario.segments
            ],
            "sdk": {},
            "curobo": {},
        }
        if curobo is not None:
            curobo.begin_scenario(scenario)
        if args.sdk_python:
            worker_row = sdk_rows.get(scenario.scenario_id)
            if worker_row is None:
                row["sdk"] = {"status": "unavailable", "failure_reason": sdk_worker_error or "SDK worker omitted scenario"}
            elif worker_row.get("status") != "ok":
                row["sdk"] = worker_row
            else:
                data = worker_row["trajectory"]
                trajectory = Trajectory(
                    np.asarray(data["q"], dtype=float),
                    None if data.get("time_s") is None else np.asarray(data["time_s"], dtype=float),
                    tuple(data["stages"]), "sdk", scenario.segments[-1].target_pose_zyx,
                    None if data.get("tcp_poses") is None else np.asarray(data["tcp_poses"], dtype=float),
                    dict(data.get("metadata", {})),
                )
                checker = curobo.collision_checker if curobo is not None else None
                metrics = validate_trajectory(
                    trajectory, target_pose_zyx=scenario.segments[-1].target_pose_zyx,
                    fk=None, collision_checker=checker,
                    joint_limits=curobo.joint_limits if curobo is not None else None,
                )
                row["sdk"] = {**worker_row, "trajectory": _add_tcp_samples(trajectory.to_jsonable(), None), **metrics}
        elif sdk is None:
            row["sdk"] = {"status": "unavailable", "failure_reason": sdk_error}
        else:
            started = time.perf_counter()
            try:
                plans = sdk.plan_scenario(scenario)
                elapsed = time.perf_counter() - started
                trajectory = _merge_segments(plans, "sdk")
                checker = curobo.collision_checker if curobo is not None else None
                metrics = validate_trajectory(trajectory, target_pose_zyx=scenario.segments[-1].target_pose_zyx, fk=sdk.fk, collision_checker=checker, joint_limits=sdk.limits)
                row["sdk"] = {"status": "ok", "planning_time_s": elapsed, "warmup_time_s": None, "trajectory": _add_tcp_samples(trajectory.to_jsonable(), sdk.fk), **metrics}
            except Exception as exc:
                row["sdk"] = {"status": "failed", "failure_reason": f"{type(exc).__name__}: {exc}", "planning_time_s": time.perf_counter() - started, "warmup_time_s": None}
        if curobo is None:
            row["curobo"] = {"status": "unavailable", "failure_reason": curobo_error or "disabled", "warmup_time_s": None}
        else:
            started = time.perf_counter()
            try:
                plans, elapsed = curobo.plan_scenario(scenario)
                trajectory = _merge_segments(plans, "curobo")
                fk = sdk.fk if sdk is not None else curobo.fk
                metrics = validate_trajectory(trajectory, target_pose_zyx=scenario.segments[-1].target_pose_zyx, fk=fk, collision_checker=curobo.collision_checker, joint_limits=sdk.limits if sdk is not None else None)
                row["curobo"] = {"status": "ok", "planning_time_s": elapsed, "warmup_time_s": curobo.warmup_time_s, **curobo.last_gpu_memory, "trajectory": _add_tcp_samples(trajectory.to_jsonable(), fk), **metrics}
            except Exception as exc:
                row["curobo"] = {"status": "failed", "failure_reason": f"{type(exc).__name__}: {exc}", "planning_time_s": time.perf_counter() - started, "warmup_time_s": curobo.warmup_time_s}
        pair_counts[_pair_category(row["sdk"], row["curobo"])] += 1
        report["scenarios"].append(row)
    report["summary"].update({
        "scenario_count": len(scenarios),
        "pair_counts": pair_counts,
        "sdk": _backend_summary([scenario["sdk"] for scenario in report["scenarios"]], len(scenarios)),
        "curobo": _backend_summary([scenario["curobo"] for scenario in report["scenarios"]], len(scenarios)),
        "sdk_unavailable": not (sdk is not None or bool(sdk_rows)),
        "curobo_unavailable": curobo is None,
    })
    if curobo is not None:
        curobo.close()
    return report


def write_csv(path: Path, report: dict) -> None:
    fields = ["scenario_id", "source", "backend", "status", "ik_success", "collision_free_complete_path", "position_error_m", "rotation_error_rad", "min_non_contact_clearance_m", "joint_path_length_rad", "tcp_path_length_m", "max_joint_step_rad", "p95_joint_step_rad", "planning_time_s", "warmup_time_s", "trajectory_duration_s", "max_velocity_rad_s", "max_acceleration_rad_s2", "gpu_memory_peak_allocated_bytes", "gpu_memory_peak_reserved_bytes", "collision_sample_count", "failure_reason"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for scenario in report["scenarios"]:
            for backend in ("sdk", "curobo"):
                row = scenario[backend]
                writer.writerow({field: row.get(field) for field in fields} | {"scenario_id": scenario["scenario_id"], "source": scenario["source"], "backend": backend})


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--csv-out", type=Path)
    parser.add_argument("--repo-root", type=Path)
    parser.add_argument("--sdk-python", type=Path, help="A7 SDK Python executable for isolated SDK baseline")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-curobo", action="store_true")
    parser.add_argument("--baseline", choices=("plan", "flow"), default="plan", help="SDK baseline: hardware_grasp._plan or grasp_pipe multi-seed split")
    parser.add_argument("--historical", type=Path, action="append", default=[])
    parser.add_argument("--random-count", type=int, default=32)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--random-position-sigma", type=float, default=0.01)
    parser.add_argument("--random-rotation-sigma", type=float, default=0.05)
    args = parser.parse_args(argv)
    report = run(args)
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    print(text)
    if args.json_out:
        args.json_out.write_text(text + "\n", encoding="utf-8")
    if args.csv_out:
        write_csv(args.csv_out, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
