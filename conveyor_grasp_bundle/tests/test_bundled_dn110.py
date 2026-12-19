"""Validate the bundled elbow geometry and grasp library without a simulator."""

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

BUNDLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUNDLE / "scripts"))
import conveyor_dn110
import run_conveyor


class BundledDN110Tests(unittest.TestCase):
    def test_default_library_matches_collision_assets_and_pose_frames(self):
        with patch.object(sys, "argv", ["run_conveyor.py"]):
            args = run_conveyor._parse_args()
        self.assertEqual(args.object_model, "dn110mm-U009")
        self.assertEqual(args.grasp_library, [BUNDLE / "grasp_library/library.json"])
        library = json.loads(args.grasp_library[0].read_text(encoding="utf-8"))
        self.assertEqual(library["object_id"], args.object_model)
        self.assertEqual(library["hand_side"], args.arm_side)
        selected = conveyor_dn110.prepare_library(library, args.library_candidate_limit)
        poses = list(conveyor_dn110.world_poses(selected, np.zeros(3), np.eye(3)))
        self.assertGreater(len(poses), 0)
        self.assertEqual(len(poses), len(selected["candidates"]))
        for pose, candidate in zip(poses, selected["candidates"]):
            np.testing.assert_allclose(pose["position"], candidate["position_object_m"])
            np.testing.assert_allclose(pose["rotation"].T @ pose["rotation"], np.eye(3), atol=1e-10)
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            conveyor_dn110.prepare_library(dict(library, source_sha256="invalid"), 1)
