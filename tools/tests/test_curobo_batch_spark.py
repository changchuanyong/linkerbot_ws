"""Run directly on Spark with the cuRobo venv."""

from pathlib import Path
import json
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from tools.curobo_offline.batch_inputs import BatchInput
from tools.curobo_offline.batch_solver import GpuBatch
from tools.curobo_offline.batch_search import Search


def main():
    from tools.curobo_offline.batch_geometry import BatchGeometry

    root = Path.cwd()
    case = json.loads((root/"config/curobo/u009_spark_replay.json").read_text(encoding="utf-8"))
    case["side"] = "right"
    case["start_joints"] = [0., -.9, 0., 1.2, 0., 0., 0.]
    # Use the right fixed-station IK smoke pose and a deliberately distant
    # synthetic obstacle to exercise the right-arm mesh and attached stages.
    pipe = np.eye(4)
    pipe[:3, 3] = [1.5, -1., .8]
    case["scene"]["object_pose"] = pipe.tolist()
    case["scene"].update(belt_center_m=[.5, 0., .60], belt_dims_m=[.68, 1., .05])
    pre = np.eye(4)
    pre[:3,:3] = Rotation.from_euler("zyx", [0., -1.2, -.9]).as_matrix()
    pre[:3, 3] = [.2323, -.4394, 1.024]
    grasp = pre.copy()
    grasp[2, 3] -= .015
    lift = grasp.copy()
    lift[2, 3] += .055
    case["candidates"] = [dict(id="right-smoke", pre=pre.tolist(), grasp=grasp.tolist(), lift=lift.tolist())]
    with TemporaryDirectory() as directory:
        path = Path(directory)/"right.json"
        path.write_text(json.dumps(case), encoding="utf-8")
        data = BatchInput.read(path)
    geometry = BatchGeometry(root, data)
    solver = GpuBatch(root, data, 8)
    try:
        report = Search(data, solver, geometry).original()
        assert all(s["ik_hits"] == 1 for s in report["independent"].values())
        assert report["chain"]["unique_results"] == 1
    finally:
        solver.close()
    print("PASS right arm 8-seed batch IK and three-stage mesh endpoint screening")


if __name__ == "__main__":
    main()
