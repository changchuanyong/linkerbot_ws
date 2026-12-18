"""Synthetic geometry tests; these do not replace testing the actual RGB-D camera."""

import copy
from pathlib import Path
import sys
import unittest
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/yolo_standalone"))
from depth_coordinates import add_center_coordinates


class DepthCoordinatesTests(unittest.TestCase):
    def setUp(self):
        self.shape = (480, 640, 3)
        self.cal = {
            "width": 640,
            "height": 480,
            "fx": 600.0,
            "fy": 600.0,
            "cx": 320.0,
            "cy": 240.0,
            "distortion": [],
            "distortion_model": "none",
        }
        self.depth = np.full(self.shape[:2], 1000, dtype=np.float32)
        self.box = {"xyxy": [360, 250, 400, 290]}

    def run_case(self, depth=None, cal=None, **kwargs):
        return add_center_coordinates(
            copy.deepcopy(self.box),
            self.shape,
            self.depth if depth is None else depth,
            self.cal if cal is None else cal,
            **kwargs,
        )

    def test_off_axis_sign_and_millimetres(self):
        d = self.run_case()
        self.assertEqual(d["depth_status"], "valid")
        np.testing.assert_allclose(d["center_uv_px"], [380, 270])
        np.testing.assert_allclose(d["xyz_camera_mm"], [100, 50, 1000])

    def test_optical_axis(self):
        self.box["xyxy"] = [300, 220, 340, 260]
        np.testing.assert_allclose(self.run_case()["xyz_camera_mm"], [0, 0, 1000])

    def test_holes_and_sparse_outliers(self):
        self.depth[267:269, 377:380] = 0
        self.depth[270, 380] = np.nan
        self.depth[272, 380] = 6000
        self.assertEqual(self.run_case()["depth_mm"], 1000)

    def test_no_depth_does_not_invent_coordinates(self):
        d = add_center_coordinates(copy.deepcopy(self.box), self.shape)
        self.assertIsNone(d["xyz_camera_mm"])
        self.assertEqual(d["depth_status"], "no_depth")
        self.assertEqual(d["center_uv_px"], [380, 270])

    def test_zero_depth(self):
        d = self.run_case(depth=np.zeros_like(self.depth))
        self.assertEqual(d["depth_status"], "insufficient_valid_depth")
        self.assertIsNone(d["xyz_camera_mm"])

    def test_mixed_foreground_background_is_not_trusted(self):
        self.depth[:, 380:] = 2000
        d = self.run_case()
        self.assertEqual(d["depth_status"], "mixed_depth_or_noisy")
        self.assertIsNone(d["xyz_camera_mm"])

    def test_depth_alignment_mismatch(self):
        d = self.run_case(depth=np.full((240, 320), 1000))
        self.assertEqual(d["depth_status"], "alignment_size_mismatch")

    def test_wrong_intrinsic_resolution(self):
        cal = dict(self.cal, width=1280)
        self.assertEqual(self.run_case(cal=cal)["depth_status"], "intrinsics_size_mismatch")

    def test_invalid_intrinsic(self):
        self.assertEqual(
            self.run_case(cal=dict(self.cal, fx=0))["depth_status"], "invalid_intrinsics"
        )

    def test_small_partial_bbox_fails_minimum_samples(self):
        self.box["xyxy"] = [0, 0, 1, 1]
        d = self.run_case()
        self.assertEqual(d["depth_status"], "insufficient_valid_depth")
        self.assertEqual(d["depth_valid_samples"], 1)

    def test_range_filter(self):
        d = self.run_case(depth=np.full_like(self.depth, 7000))
        self.assertEqual(d["depth_status"], "insufficient_valid_depth")

    def test_distorted_ray_backprojection(self):
        coeff = [0.13, -0.025, 0.001, -0.002, 0.004, 0, 0, 0]
        k = np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1]], np.float64)
        point, _ = cv2.projectPoints(
            np.array([[120.0, 60.0, 1000.0]]), np.zeros(3), np.zeros(3), k, np.array(coeff)
        )
        u, v = point[0, 0]
        self.box["xyxy"] = [u - 20, v - 20, u + 20, v + 20]
        cal = dict(self.cal, distortion=coeff, distortion_model="OBDistortionModel.BROWN_CONRADY")
        np.testing.assert_allclose(
            self.run_case(cal=cal)["xyz_camera_mm"], [120, 60, 1000], atol=0.001
        )

    def test_unsupported_distortion_not_silently_ignored(self):
        cal = dict(self.cal, distortion=[0.1, 0, 0, 0, 0], distortion_model="INVERSE_BROWN_CONRADY")
        self.assertEqual(self.run_case(cal=cal)["depth_status"], "unsupported_distortion_model")


if __name__ == "__main__":
    unittest.main(verbosity=2)
