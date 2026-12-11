"""Tests for recorded-path staging shared with replay_drag_state."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import grasp_pipe


class RecordedReplayPathTests(unittest.TestCase):
    def test_palm_to_cad_bounds_center_distance(self):
        T_base_object = np.eye(4)
        T_base_object[:3, 3] = [1.0, 2.0, 3.0]
        T_base_palm = np.eye(4)
        T_base_palm[:3, 3] = [1.0, 2.0, 4.0]
        object_data = {"bounds_object_m": [[-0.1, -0.2, 0.0], [0.1, 0.2, 0.4]]}

        result = grasp_pipe.palm_object_center_metrics(
            T_base_object, T_base_palm, object_data)

        np.testing.assert_allclose(result["object_center_base_m"], [1.0, 2.0, 3.2])
        np.testing.assert_allclose(result["palm_minus_center_base_m"], [0.0, 0.0, 0.8])
        self.assertAlmostEqual(result["distance_m"], 0.8)
        self.assertAlmostEqual(result["distance_mm"], 800.0)

    def test_staging_replays_csv_suffix_from_nearest_sample_to_final(self):
        recorded = np.zeros((5, 7), dtype=float)
        recorded[:, 0] = [0.0, 0.1, 0.2, 0.1, 0.3]
        current = recorded[1].copy()
        nearest, error, bridge, waypoints = grasp_pipe.build_recorded_path_waypoints(
            current, recorded, max_step=0.05, simplify_tolerance=0.0,
            max_start_delta=0.6,
        )

        self.assertEqual(nearest, 1)
        self.assertAlmostEqual(error, 0.0)
        self.assertAlmostEqual(bridge, 0.0)
        np.testing.assert_allclose(waypoints[-1], recorded[-1])
        self.assertGreater(len(waypoints), 1)
        self.assertTrue(np.all(np.max(np.abs(np.diff(
            np.vstack((current, waypoints)), axis=0)), axis=1) <= 0.05 + 1e-12))

    def test_rejects_start_too_far_from_recorded_path(self):
        recorded = np.zeros((3, 7), dtype=float)
        current = np.ones(7)
        with self.assertRaisesRegex(RuntimeError, "超过 --max-start-delta"):
            grasp_pipe.build_recorded_path_waypoints(
                current, recorded, max_step=0.1, simplify_tolerance=0.015,
                max_start_delta=0.6,
            )


if __name__ == "__main__":
    unittest.main()
