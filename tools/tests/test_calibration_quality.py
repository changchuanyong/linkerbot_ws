"""No real camera, CAN, ROS or motor access."""
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calibration import calibration_acceptance as acceptance
from calibration import calibration_quality as quality
from calibration import calibration_stillness as stillness
import grasp_camera
import grasp_pipe
from test_calibration_charuco import cal, manual, matrix, synthetic_poses


class WindowTests(unittest.TestCase):
    def test_spans_use_every_pair_and_gaps_restart(self):
        args = manual.parse_args(["--serial", "test"])
        self.assertEqual((args.frames_per_sample, args.stable_seconds, args.max_joint_spread,
                          args.max_fk_mm, args.max_fk_deg), (15, .8, .005, .3, .05))
        for option in ("--stable-seconds", "--max-fk-mm", "--max-fk-deg", "--max-joint-spread"):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                manual.parse_args(["--serial", "test", option, "nan"])
        window = stillness.Window(args)
        for delta, angle in ((.0002, 0.), (0., .03)):
            window.clear()
            for i, sign in enumerate([0, -1, 1]):
                T = matrix([0., np.radians(sign * angle), 0.], [0., 0., delta * sign])
                reset = window.push(i * .1, np.zeros(7), T)
                self.assertEqual(bool(reset), i == 2)
            self.assertEqual(window.elapsed, 0.)
        self.assertIn("gap", window.push(.7, np.zeros(7), np.eye(4)))
        self.assertIn("joint", window.push(.8, np.ones(7)*.01, np.eye(4)))

    def test_missed_detection_during_movement_discards_earlier_frames(self):
        args = cal.parse_args(["--serial", "test", "--target", "charuco", "--no-preview",
                               "--frames-per-pose", "2", "--stable-seconds", "0.08"])
        arm, camera = Mock(), Mock()
        arm.get_feedback.return_value = SimpleNamespace(
            is_fresh=lambda age: True, joints=[SimpleNamespace(angle=0.)]*7)
        arm.forward_kinematics.side_effect = [
            SimpleNamespace(x=x, y=0., z=0., rx=0., ry=0., rz=0.)
            for x in (0., .001, 0., 0., 0.)]
        clock = [0.]
        def read(timeout):
            clock[0] += .06
            return np.zeros((4, 4, 3), np.uint8), None, None, None, {}
        camera.next_frame.side_effect = read
        good = (("ChArUco", np.eye(4), .2, None), None)
        with patch.object(cal, "time", SimpleNamespace(monotonic=lambda: clock[0])), \
             patch.object(cal, "detect_target", side_effect=[good, (None, None), good, good, good]):
            sample, _ = cal.capture_tag_pose(camera, cv2, None, args, "test", None, 0, arm=arm)
        self.assertEqual(sample["frames_used"], 3)
        self.assertEqual(arm.forward_kinematics.call_count, 5)
        self.assertAlmostEqual(sample["stillness"]["fk_span_mm"], 0.)


class QualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.X, _, samples = synthetic_poses(48, 15)
        for i, sample in enumerate(samples):
            sample["camera_metadata"] = dict(serial="TEST", frame_id="gemini_color_optical_frame",
                                             rgb_resolution=[848, 480])
            for j, frame in enumerate(sample["charuco_frames"]):
                frame["timestamp_ms"] = 10000 + i * 1000 + j * 40
        cls.fit = cls.root / "fit"
        cls.check = cls.root / "check"
        with contextlib.redirect_stdout(io.StringIO()):
            for folder, group in [(cls.fit, samples[:40]), (cls.check, samples[40:])]:
                args = manual.parse_args(["--serial", "TEST", "--output-dir", str(folder)])
                sol = cal.solve_eye_to_hand(cv2, group)
                cal.write_outputs(args, group, *sol, group[0]["camera_metadata"], None)
        cls.meta, cls.samples, cls.held = acceptance.load_batches(cls.fit, cls.check)
        cls.points = {}
        for site in acceptance.SITES:
            base = np.array([.04*(int(site[1])-2), -.6+.04*(int(site[2])-2),
                             .1 if site[0]=="L" else .2])
            camera = cls.X[:3, :3].T @ (base-cls.X[:3, 3])
            cls.points[site] = [*camera, *base]

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_multi_seed_and_weighting(self):
        self.assertEqual({r["initial_solver"] for r in self.meta["global_reprojection"]["attempts"]},
                         {"SHAH", "LI"})
        results = quality.compare(self.samples, self.held)
        for key in ("raw", "equal", "median"):
            report = results[key]["global_reprojection"]
            self.assertTrue(report["accepted"])
            self.assertGreater(report["normalized_sigma_min"], 0)
            self.assertGreaterEqual(report["normalized_condition"], 1)
            self.assertLess(results[key]["check_rms_mm"], 2)
        self.assertLess(results["median"]["global_reprojection"]["corners"],
                        results["raw"]["global_reprojection"]["corners"])

    def test_resampling_whole_poses_and_failures(self):
        def solve(cv, rows, **kwargs):
            if len(rows) == 30:
                raise ValueError("unstable subset")
            return self.X, None, "test", dict(global_reprojection=dict(
                accepted=True, normalized_condition=3)), None
        with patch.object(cal, "solve_eye_to_hand", side_effect=solve):
            stats = quality.stability(self.samples, self.X, np.array([[0., 0., .5]]),
                                      mode="raw", repeats=3)
        self.assertEqual(stats["subset30"]["summary"]["failed"], 3)
        self.assertEqual(len(set(stats["subset30"]["trials"][0]["indices"])), 30)
        self.assertLess(len(set(stats["bootstrap"]["trials"][0]["indices"])), 40)
        self.assertEqual(stats["leave_one_out"]["summary"]["successful"], 40)
        self.assertEqual(stats["leave_one_out"]["trials"][5]["omitted"], "pose_5")

    def test_duplicate_holdout_and_invalid_measurements(self):
        with self.assertRaises(ValueError):
            acceptance.load_batches(self.fit, self.fit)
        for value in (float("nan"), -1.):
            pts = {k: list(v) for k, v in self.points.items()}
            pts["L11"][2] = value
            with self.assertRaises(ValueError):
                acceptance.physical_errors(self.X, pts)
        with self.assertRaises(ValueError):
            acceptance.physical_errors(self.X, {"L11": [0]*6})
        flat = {k: [*v[:5], .1] for k, v in self.points.items()}
        with self.assertRaises(ValueError):
            acceptance.physical_errors(self.X, flat)

    def test_validate_pass_fail_tamper_and_gate(self):
        path = self.root / "points.csv"
        args = grasp_pipe.parse_args(["--execute", "--serial", "TEST"])
        for offset, code in [(0., 0), (.01, 2)]:
            out = self.root / str(code)
            with path.open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(acceptance.HEADER)
                for site, xyz in self.points.items():
                    writer.writerow([site, *xyz[:5], xyz[5] + offset])
            status = quality.main(["validate", "--fit", str(self.fit), "--check", str(self.check),
                                   "--points", str(path), "--out", str(out), "--source", "mock jig"])
            self.assertEqual(status, code)
            self.assertEqual((out / "validated.json").exists(), code == 0)
        data = json.loads((self.root / "0/validated.json").read_text())
        acceptance.require_execution(data, args)
        for key, val in (("serial", "OTHER"), ("side", "right"), ("tcp", [0., 0., .1])):
            with patch.object(args, key, val), self.assertRaises(RuntimeError):
                acceptance.require_execution(data, args)
        data["T_base_camera"][0][3] += .01
        with self.assertRaises(RuntimeError):
            acceptance.require_execution(data, args)
        for fake in (self.meta, dict(self.meta, independent_validation_passed=True)):
            with patch.object(Path, "read_text", return_value=json.dumps(fake)), \
                 patch.object(grasp_pipe.grasp_camera, "session") as camera, \
                 self.assertRaisesRegex(RuntimeError, "拒绝 --execute"):
                grasp_pipe.run(args)
            camera.assert_not_called()

    def test_bad_held_rotation_blocks_even_perfect_reference_points(self):
        held = [dict(s, T_camera_tag=s["T_camera_tag"] @ matrix([.02, 0., 0.], [0., 0., 0.]))
                for s in self.held]
        report, result = acceptance.validate(self.meta, self.samples, held, self.points, "mock jig")
        self.assertIn("check_rms_deg", report["failed"])
        self.assertFalse(result["independent_validation_passed"])

    def test_camera_service_checks_real_serial(self):
        node, executor, service = Mock(), Mock(), Mock()
        client = node.create_client.return_value
        future = client.call_async.return_value
        future.done.return_value = True
        future.result.return_value = SimpleNamespace(success=True, info=SimpleNamespace(serial_number="TEST"))
        with patch.dict(sys.modules, {
                "orbbec_camera_msgs.srv": SimpleNamespace(GetDeviceInfo=service),
                "rclpy.executors": SimpleNamespace(SingleThreadedExecutor=Mock(return_value=executor))}):
            grasp_camera.verify_camera(node, "/gemini", "TEST")
            with self.assertRaises(RuntimeError):
                grasp_camera.verify_camera(node, "/gemini", "OTHER")
            client.wait_for_service.return_value = False
            with self.assertRaises(RuntimeError):
                grasp_camera.verify_camera(node, "/gemini", "TEST")
        self.assertEqual(executor.shutdown.call_count, 3)

    def test_uneven_pose_loss_changes_fit(self):
        rows = [dict(s) for s in self.samples]
        for s in rows[::2]:
            s["charuco_frames"] = s["charuco_frames"][:2]
            s["frames_used"] = 2
        raw = cal.solve_eye_to_hand(cv2, rows, weighting="raw", verbose=False)
        equal = cal.solve_eye_to_hand(cv2, rows, weighting="equal", verbose=False)
        self.assertTrue(equal[3]["global_reprojection"]["accepted"])
        self.assertGreater(np.linalg.norm(raw[0]-equal[0]), 1e-7)

    def test_observe_is_camera_only(self):
        args = manual.parse_args(["--serial", "TEST"])
        cam = Mock()
        cam.next_frame.side_effect = [
            (None, None, None, None, dict(timestamp_ms=i)) for i in range(20)]
        T = np.eye(4)
        T[2, 3] = .45
        with patch.object(cal, "detect_target", return_value=(("ChArUco", T, 0., None), None)):
            xyz, span = quality.observe_center(cam, None, args)
        np.testing.assert_allclose(xyz, [.0625, .0625, .45])
        self.assertAlmostEqual(span, 0.)
