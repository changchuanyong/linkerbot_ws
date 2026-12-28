"""A7 SDK worker for the offline batch search. Run it in the SDK Python."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from multiprocessing import get_context
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from .sdk_backend import SdkBaseline, _candidate_seeds
from .validator import pose_error

_MODEL = None
_SEED_COUNT = 8


def initialize(side, tcp, count):
    global _MODEL, _SEED_COUNT
    _MODEL = SdkBaseline(side=side, tcp_offset_m=tcp)
    _SEED_COUNT = count


@dataclass
class Request:
    pose: list[float]
    primary: list[float]


def solve(request):
    target = _MODEL.Pose.from_list(request.pose)
    best = None
    for index, seed in enumerate(_candidate_seeds(request.primary, _MODEL.limits, _SEED_COUNT)):
        try:
            joints = _MODEL.model.inverse_kinematics(target, current_angles=seed)
        except Exception:
            # The SDK baseline treats an IK exception as a failed seed.
            continue
        q = np.asarray(joints, dtype=float)
        pe, re = pose_error(request.pose, _MODEL.fk(q))
        limits = np.asarray(_MODEL.limits)
        if (not np.isfinite(q).all() or pe > .001 or re > .01 or
            np.any(q < limits[:, 0]) or np.any(q > limits[:, 1])):
            continue
        score = float(np.max(np.abs(q-request.primary)))
        if best is None or score < best[0]:
            best = (score, q.tolist(), index)
    return None if best is None else best[1]


def main():
    config = json.loads(sys.stdin.readline())
    with ProcessPoolExecutor(max_workers=config["workers"], mp_context=get_context("spawn"),
                             initializer=initialize, initargs=(config["side"], config["tcp"], config["seeds"])) as executor:
        for line in sys.stdin:
            request = json.loads(line)
            targets = np.array(request["targets"])
            angles = Rotation.from_matrix(targets[:, :3, :3]).as_euler("zyx")[:, ::-1]
            poses = np.concatenate((targets[:, :3, 3], angles), axis=1)
            jobs = [Request(row.tolist(), seed) for row, seed in zip(poses, request["primary"], strict=True)]
            print(json.dumps(list(executor.map(solve, jobs, chunksize=8)), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
