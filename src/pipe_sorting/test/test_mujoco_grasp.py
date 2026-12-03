import os
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[3]
MODEL = Path(
    os.environ.get(
        "A7_O6_MJCF",
        ROOT / "third_party/xiaobing_code/a7_o6_robot_sim/mujoco/a7_o6_dn110.xml",
    )
)


def _simulation_available():
    try:
        import mujoco  # noqa: F401
    except ImportError:
        return False
    return MODEL.is_file()


@unittest.skipUnless(_simulation_available(), "MuJoCo environment and DN110 scene are required")
class MujocoGraspTests(unittest.TestCase):
    def test_rim_grasp_and_lift(self):
        from pipe_sorting.mujoco_grasp import SimBackend

        backend = SimBackend(MODEL)
        backend.prepare()
        backend.open_hand()
        backend.approach()
        backend.descend()
        backend.close_hand()
        backend.lift()
        evidence = backend.verify_lift()
        self.assertGreaterEqual(evidence["lift_m"], 0.05)
        self.assertGreaterEqual(evidence["clearance_m"], 0.008)
        self.assertLess(evidence["tilt_deg"], 30.0)
        self.assertLess(evidence["speed_m_s"], 0.20)
        self.assertGreater(min(evidence["thumb_force_n"], evidence["finger_force_n"]), 0.03)
        self.assertLessEqual(evidence["table_force_n"], 0.01)
        self.assertAlmostEqual(evidence["hold_s"], 0.4, delta=1e-6)
