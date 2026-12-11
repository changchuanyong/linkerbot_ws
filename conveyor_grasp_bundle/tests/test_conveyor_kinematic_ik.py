import sys
import time
import unittest
from pathlib import Path
import numpy as np
import mujoco
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from conveyor_kinematic_ik import KinematicIK

class KinematicIKTests(unittest.TestCase):
    def setUp(self):
        self.model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <body pos=".4 -.2 .3" euler="0 0 37">
            <joint name="yaw" type="hinge" axis="0 0 1" range="-150 150"/>
            <geom type="capsule" size=".02" fromto="0 0 0 .3 0 0"/>
            <body pos=".3 0 0"><joint name="pitch" axis="0 1 0" range="-150 150"/>
              <geom type="capsule" size=".02" fromto="0 0 0 .2 0 0"/>
              <body name="palm" pos=".2 0 0"><geom size=".02"/></body>
            </body>
          </body></worldbody></mujoco>''')
        self.data = mujoco.MjData(self.model)
        self.body = self.model.body('palm').id

    def test_world_pose_converges_and_leaves_simulation_state_unchanged(self):
        self.data.qpos[:] = [.35, -.5]
        mujoco.mj_forward(self.model, self.data)
        position = self.data.xpos[self.body].copy()
        rotation = self.data.xmat[self.body].reshape(3, 3).copy()
        self.data.qpos[:] = [0, 0]
        mujoco.mj_forward(self.model, self.data)
        saved = self.data.qpos.copy()
        ik = KinematicIK(self.model, self.body, np.array([0, 1]))
        q, pe, re = ik.solve(self.data.qpos, position, rotation, [saved], 100)
        self.assertLess(pe, .0006)
        self.assertLess(re, .012)
        np.testing.assert_array_equal(saved, self.data.qpos)
        self.data.qpos[:] = q
        mujoco.mj_forward(self.model, self.data)
        np.testing.assert_allclose(self.data.xpos[self.body], position, atol=.0006)

    def test_expired_deadline_returns_without_claiming_solution(self):
        ik = KinematicIK(self.model, self.body, np.array([0, 1]))
        q, pe, re = ik.solve(self.data.qpos, [1, 1, 1], np.eye(3), [[0, 0]],
                             deadline=time.monotonic()-1)
        self.assertIsNone(q)
        self.assertTrue(np.isinf(pe) and np.isinf(re))

if __name__ == '__main__': unittest.main()
