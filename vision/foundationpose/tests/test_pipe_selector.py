"""Eight-class selector regression tests; no camera, GPU, or engine required."""

import json
import multiprocessing as mp
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/fdpose_perception"))
from fdpose_perception.adapters.pipe_yolo import PipeYoloDetector
from fdpose_perception.adapters.pipe_yolo_convnext import PipeYoloConvNeXtDetector
from fdpose_perception.live_pose import parse_args
from fdpose_perception.pipe_catalog import load_catalog, load_mesh_file
from fdpose_perception.preview import _read_selection, _set_selection
from fdpose_perception.recording import Recorder

CLASSES = ROOT / "assets/weights/pipe_yolo/classes.txt"
PARTS = ROOT / "config/parts"


class PipeSelectorTests(unittest.TestCase):
    def test_chinese_cli_targets_resolve_to_original_mesh_profiles(self):
        expected_parts = (
            "dn50_u031",
            "dn50_u014",
            "dn50_u010",
            "dn75x50_u004",
            "dn110_u031",
            "dn110_u009",
            "dn110_u033",
            "dn110_u030",
        )
        meta = ROOT / "models/convnext_zhongcai_3061_fp16.json"
        names = json.loads(meta.read_text(encoding="utf-8"))["classes"]
        self.assertEqual(names, (ROOT / "classes.txt").read_text(encoding="utf-8").splitlines())
        self.assertEqual(names, CLASSES.read_text(encoding="utf-8").splitlines())
        with patch("fdpose_perception.live_pose.validate_inputs"):
            for class_id, (name, part) in enumerate(zip(names, expected_parts, strict=True)):
                with self.subTest(target=name):
                    args = parse_args(["--serial", "test", "--target", name])
                    self.assertEqual(
                        (args.class_id, args.class_name, args.part), (class_id, name, part)
                    )

    def test_export_keeps_the_chinese_class_name(self):
        with TemporaryDirectory() as tmp:
            recorder = Recorder(tmp, np.eye(4), class_name="中财PVC110直接")
            pose = np.eye(4)
            pose[2, 3] = 1
            recorder.open()
            try:
                recorder.write_pose(pose, 1, 0, "register", 1)
            finally:
                recorder.close()
            output = (Path(tmp) / "poses.jsonl").read_text(encoding="utf-8")
            self.assertIn("中财PVC110直接", output)
            self.assertEqual(json.loads(output)["class_name"], "中财PVC110直接")

    def test_catalog_matches_classes_and_loads_meshes(self):
        targets = load_catalog(CLASSES, PARTS, ROOT)
        self.assertEqual(len(targets), 8)
        self.assertEqual(targets[3].name, "中财PVC75*50斜三通")
        self.assertEqual(targets[4].part, "dn110_u031")
        for target in targets:
            with self.subTest(pipe=target.name):
                mesh = load_mesh_file(target.mesh, target.units)
                self.assertGreater(len(mesh.faces), 1000)
                self.assertTrue(np.all((mesh.extents > 0.04) & (mesh.extents < 0.25)))

    def test_bad_class_order_fails_early(self):
        with TemporaryDirectory() as tmp:
            names = Path(tmp) / "classes.txt"
            names.write_text("\n".join(reversed(CLASSES.read_text().splitlines())))
            with self.assertRaisesRegex(ValueError, "Class order mismatch"):
                load_catalog(names, PARTS, ROOT)

    def test_missing_part_profile_fails_early(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "No part profile"):
                load_catalog(CLASSES, tmp, ROOT)

    def test_empty_convnext_candidates_keep_detector_diagnostics_schema(self):
        detector = object.__new__(PipeYoloConvNeXtDetector)
        detection, info = detector._classify_candidates(
            np.zeros((32, 32, 3), dtype=np.uint8),
            [],
            1.0,
            {"confidence_candidate_count": 0, "edge_candidate_count": 0},
        )
        self.assertIsNone(detection)
        self.assertEqual(info["candidate_count"], 0)
        self.assertEqual(info["accepted_count"], 0)
        self.assertEqual(info["classifier_ms"], 0.0)

    def test_select_class_reuses_one_engine(self):
        raw = np.zeros((1, 12, 8400), dtype=np.float32)
        for i in range(8):
            raw[0, :4, i] = [100 + i * 50, 280, 36, 45]
            raw[0, 4 + i, i] = 0.90 - i * 0.02
        targets = load_catalog(CLASSES, PARTS, ROOT)
        session = Mock()
        session.names = [target.name for target in targets]
        session.get_inputs.return_value = [SimpleNamespace(name="rgb")]
        session.run.return_value = [raw]
        with patch(
            "fdpose_perception.adapters.pipe_trt_session.TensorRTSession", return_value=session
        ) as ctor:
            detector = PipeYoloDetector(Path("fake.engine"), 4)
            for target in targets:
                detector.set_reference_box([0, 0, 1, 1])
                detector.select_class(target.class_id)
                self.assertIsNone(detector.reference_box)
                self.assertEqual(detector.last_candidates, [])
                box, _, _ = detector.predict(np.zeros((640, 640, 3), dtype=np.uint8))
                self.assertAlmostEqual(float((box[0] + box[2]) / 2), 100 + 50 * target.class_id)
                self.assertEqual(detector.last_candidates[0]["class_name"], target.name)
            ctor.assert_called_once()

    def test_reselection_roundtrip_gets_new_revision(self):
        selection = mp.get_context("spawn").Array("q", [0, 4])
        self.assertFalse(_set_selection(selection, 4))
        _set_selection(selection, 3)
        _set_selection(selection, 4)
        self.assertEqual(_read_selection(selection), (2, 4))


if __name__ == "__main__":
    unittest.main()
