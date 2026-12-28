import json

import numpy as np
import pytest

from tools.curobo_offline.batch_inputs import BatchInput, coarse, refine
from tools.curobo_offline.batch_search import Search


@pytest.fixture
def case(tmp_path):
    target = np.eye(4)
    pre = target.copy()
    pre[0, 3] = .08
    lift = target.copy()
    lift[2, 3] = .04
    payload = dict(side="left", tcp_offset_m=[0]*3, start_joints=[0]*7,
                   candidates=[dict(id="example", pre=pre.tolist(), grasp=target.tolist(), lift=lift.tolist())])
    path = tmp_path/"batch.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return BatchInput.read(path)


def test_nominal_sampling_preserves_historical_targets(case):
    nominal = coarse(case, [0], [.08], [0.], [0.])
    assert np.allclose(nominal.targets, case.targets)
    fine = refine(case, nominal, {0: .01}, keep=1, step=2)
    assert len(fine.parents) == 13
    assert not np.any(np.all(fine.params == nominal.params[0], axis=1))


def test_chain_uses_accepted_configuration_as_next_seed(case):
    class Solver:
        def solve(self, matrices, primary):
            result = np.repeat(primary[:, None]+.1, 2, axis=1)
            result[:, 1] += .1
            return result, np.ones(result.shape[:2], dtype=bool)

    class Geometry:
        calls = []

        def clearance(self, joints, stage, contact=None):
            self.calls.append((stage, contact))
            return np.array([-.01, .01])

    variants = coarse(case, [0], [.08], [0.], [0.])
    geometry = Geometry()
    report, _ = Search(case, Solver(), geometry).chain(variants)
    rows = report["results"]
    assert len(rows) == 1
    assert rows[0]["candidate_id"] == "example"
    assert np.allclose(rows[0]["joint_positions"]["pre"], .2)
    assert np.allclose(rows[0]["joint_positions"]["grasp"], .4)
    assert np.allclose(rows[0]["joint_positions"]["lift"], .6)
    assert [c[0] for c in geometry.calls] == ["pre", "grasp", "lift"]
    assert np.allclose(geometry.calls[-1][1], case.targets[1, [0, 0]])


def test_chain_returns_empty_when_all_pregrasp_endpoints_collide(case):
    class Solver:
        def solve(self, matrices, primary):
            return primary[:, None], np.ones((len(matrices), 1), dtype=bool)

    class Geometry:
        def clearance(self, joints, stage, contact=None):
            assert stage == "pre"
            return np.full(len(joints), -.01)

    variants = coarse(case, [0], [.08], [0.], [0.])
    report, _ = Search(case, Solver(), Geometry()).chain(variants)
    assert report["pre"]["ik_hits"] == 1
    assert not report["results"]
    assert report["grasp"]["tested"] == 0
