#!/usr/bin/env python3
"""Export static grasp-library targets for the offline batch search."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import grasp_cli
import grasp_ik
import ik_parallel
from curobo_offline.batch_inputs import transform, vector


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--object", type=Path)
    options = parser.parse_args(argv)
    case = json.loads(options.case.read_text(encoding="utf-8"))
    scene = case["scene"]
    object_pose = transform(scene["object_pose"], "object_pose")
    start = vector(case["start_joints"], (7,), "start_joints").tolist()
    flags = ["--static-scene", "--ik-search-all", "--candidate-limit", "0",
             "--side", case["side"], "--tcp", *map(str, case["tcp_offset_m"])]
    for option, value in (("--library", options.library), ("--object", options.object)):
        if value is not None:
            flags.extend((option, str(value)))
    args = grasp_cli.parse_args(flags, "Offline cuRobo candidate export")
    model, pose = ik_parallel._kinematics(args.side, args.tcp)
    library = json.loads(args.library.read_text(encoding="utf-8"))
    obj = json.loads(args.object.read_text(encoding="utf-8"))
    args.ik_shortlist_size = len(library["candidates"])
    records = []

    class TargetsCaptured(Exception):
        """Stop the offline planner before it calls IK."""

    def capture(_args, candidates, _serial_count, prepare, *_):
        for candidate in candidates:
            result = prepare(candidate)
            records.append(dict(id=candidate["candidate_id"], pre=result["T_pre_tcp"].tolist(),
                                grasp=result["T_grasp_tcp"].tolist(), lift=result["T_lift_tcp"].tolist()))
        raise TargetsCaptured

    with patch.object(ik_parallel, "ordered_pregrasps", capture):
        try:
            grasp_ik.plan_library_grasp(args, model, pose, start, model.get_joint_limits(), object_pose, library, obj)
        except TargetsCaptured:
            pass
    if not records:
        raise RuntimeError("historical candidate export did not reach the IK stage")
    options.out.write_text(json.dumps({**case, "candidates": records}, indent=2)+"\n", encoding="utf-8")
    print(f"Exported {len(records)} candidates to {options.out}")


if __name__ == "__main__":
    main()
