"""Run the SDK baseline in the A7/Pinocchio Python environment.

The Spark deployment keeps the SDK environment on NumPy 1.x and CuRobo in a
GPU environment with NumPy 2.x. This worker keeps those AB backends isolated.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from .sdk_backend import SdkBaseline, SdkFlowBaseline
from .types import Scenario


def _tuple(values, size, name):
    if not isinstance(values, (list, tuple)) or len(values) != size:
        raise ValueError(f"{name} must contain {size} numbers")
    return tuple(float(value) for value in values)


def load_input(path: Path) -> list[Scenario]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    rows = data.get("scenarios", data if isinstance(data, list) else None)
    if not isinstance(rows, list) or not rows:
        raise ValueError("input JSON must contain a non-empty scenarios list")
    from .types import Segment

    scenarios = []
    for row in rows:
        segments = tuple(
            Segment(str(segment["name"]), _tuple(segment["target_pose_zyx"], 6, "target_pose_zyx"))
            for segment in row["segments"]
        )
        scenarios.append(Scenario(
            scenario_id=str(row["scenario_id"]), source=str(row.get("source", "user")),
            side=str(row.get("side", "right")),
            tcp_offset_m=_tuple(row.get("tcp_offset_m", [0, 0, 0]), 3, "tcp_offset_m"),
            start_joints=_tuple(row["start_joints"], 7, "start_joints"),
            segments=segments, metadata=dict(row.get("metadata", {})),
        ))
    return scenarios


def run(path: Path, baseline: str = "plan") -> dict:
    scenarios = load_input(path)
    backends = {}
    rows = []
    for scenario in scenarios:
        key = (scenario.side, scenario.tcp_offset_m)
        if key not in backends:
            if baseline == "flow":
                backends[key] = SdkFlowBaseline(side=scenario.side, tcp_offset_m=scenario.tcp_offset_m)
            else:
                backends[key] = SdkBaseline(side=scenario.side, tcp_offset_m=scenario.tcp_offset_m)
        backend = backends[key]
        started = time.perf_counter()
        try:
            plans = backend.plan_scenario(scenario)
            from curobo_ab import _merge_segments

            trajectory = _merge_segments(plans, "sdk")
            rows.append({
                "scenario_id": scenario.scenario_id,
                "source": scenario.source,
                "status": "ok",
                "planning_time_s": time.perf_counter() - started,
                "warmup_time_s": None,
                "trajectory": trajectory.to_jsonable(),
            })
        except Exception as exc:
            rows.append({
                "scenario_id": scenario.scenario_id,
                "source": scenario.source,
                "status": "failed",
                "planning_time_s": time.perf_counter() - started,
                "warmup_time_s": None,
                "failure_reason": f"{type(exc).__name__}: {exc}",
            })
    return {"schema": "curobo-sdk-worker/v1", "scenarios": rows}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--baseline", choices=("plan", "flow"), default="plan")
    args = parser.parse_args(argv)
    print(json.dumps(run(args.input, args.baseline), ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
