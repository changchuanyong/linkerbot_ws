"""Camera adapter contract tests with simulated SDK frames, not physical hardware."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace as NS
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/yolo_standalone"))
import detect


class Profile:
    def as_video_stream_profile(self):
        return self

    def get_intrinsic(self):
        return NS(width=8, height=6, fx=100.0, fy=110.0, cx=4.0, cy=3.0)

    def get_distortion(self):
        return NS(
            model="OBCameraDistortionModel.NONE", k1=0, k2=0, k3=0, k4=0, k5=0, k6=0, p1=0, p2=0
        )


class Frame:
    def __init__(self, depth=False, width=8, height=6, timestamp=1000000):
        self.depth, self.w, self.h, self.timestamp = depth, width, height, timestamp

    def get_width(self):
        return self.w

    def get_height(self):
        return self.h

    def get_format(self):
        return "Y16" if self.depth else "RGB"

    def get_data(self):
        if self.depth:
            return np.full((self.h, self.w), 4000, np.uint16).tobytes()
        return np.tile(np.array([255, 0, 0], np.uint8), (self.h, self.w, 1)).tobytes()

    def get_depth_scale(self):
        return 0.25

    def get_timestamp_us(self):
        return self.timestamp

    def get_stream_profile(self):
        return Profile()


class Frames:
    def __init__(self, depth):
        self.depth = depth

    def get_color_frame(self):
        return Frame()

    def get_depth_frame(self):
        return self.depth

    def as_frame_set(self):
        return self


def fake_sdk(aligned_width=8, skew_us=20000, unavailable_kind=None):
    state = NS(
        started=0,
        stopped=0,
        aligned=0,
        sync=False,
        match=False,
        streams=[],
        profile_requests=[],
        default_requests=[],
    )

    class Profiles:
        def __init__(self, kind):
            self.kind = kind

        def get_video_stream_profile(self, width, height, fmt, fps):
            state.profile_requests.append((self.kind, width, height, fmt, fps))
            if self.kind == unavailable_kind:
                raise RuntimeError("No matching stream profile")
            return Profile()

        def get_default_video_stream_profile(self):
            state.default_requests.append(self.kind)
            return Profile()

    class Config:
        def enable_stream(self, profile):
            state.streams.append(profile)

        def set_frame_aggregate_output_mode(self, mode):
            state.aggregate = mode

    class Pipeline:
        def __init__(self, device):
            pass

        def get_stream_profile_list(self, kind):
            return Profiles(kind)

        def enable_frame_sync(self):
            state.sync = True

        def start(self, config):
            state.started += 1

        def wait_for_frames(self, timeout):
            return Frames(Frame(True, 4, 3, 1000000 + skew_us))

        def stop(self):
            state.stopped += 1

    class Align:
        def __init__(self, align_to_stream):
            state.align_target = align_to_stream

        def set_match_target_resolution(self, yes):
            state.match = yes

        def process(self, frames):
            state.aligned += 1
            return Frames(Frame(True, aligned_width, 6, 1000000 + skew_us))

    ob = NS(
        Pipeline=Pipeline,
        Config=Config,
        AlignFilter=Align,
        OBFormat=NS(MJPG="MJPG", RGB="RGB", BGR="BGR", YUYV="YUYV", Y16="Y16"),
        OBSensorType=NS(COLOR_SENSOR="color", DEPTH_SENSOR="depth"),
        OBFrameAggregateOutputMode=NS(FULL_FRAME_REQUIRE="full"),
        OBStreamType=NS(COLOR_STREAM="color"),
    )
    return ob, state


class AdapterTests(unittest.TestCase):
    def make_inventory(self, ob):
        return (ob, object(), [(object(), {"name": "Orbbec Gemini 335L", "serial": "HEAD_TEST"})])

    def test_aligned_depth_scale_rgb_intrinsics_and_cleanup(self):
        ob, state = fake_sdk()
        with patch.object(detect, "list_devices", return_value=self.make_inventory(ob)):
            gen = detect.camera_frames("HEAD_TEST")
            frame = next(gen)
            gen.close()
        self.assertEqual(frame["depth_mm"].shape, (6, 8))
        np.testing.assert_allclose(frame["depth_mm"], 1000.0)
        np.testing.assert_array_equal(frame["image"][0, 0], [0, 0, 255])
        self.assertEqual(frame["calibration"]["fx"], 100.0)
        self.assertEqual(frame["color_timestamp_ms"], 1000.0)
        self.assertEqual(frame["depth_timestamp_ms"], 1020.0)
        self.assertTrue(state.sync and state.match)
        self.assertEqual(state.align_target, "color")
        self.assertEqual(state.stopped, 1)
        self.assertEqual(len(state.streams), 2)
        self.assertEqual(
            state.profile_requests,
            [
                ("color", 1280, 720, "MJPG", 30),
                ("depth", 1280, 720, "Y16", 30),
            ],
        )

    def test_misaligned_depth_cannot_be_resized_into_xyz(self):
        ob, state = fake_sdk(aligned_width=4)
        with patch.object(detect, "list_devices", return_value=self.make_inventory(ob)):
            with self.assertRaisesRegex(RuntimeError, "dimensions"):
                next(detect.camera_frames("HEAD_TEST"))
        self.assertEqual(state.stopped, 1)

    def test_timestamp_skew_never_yields_wrong_depth(self):
        ob, state = fake_sdk(skew_us=1000000)
        with patch.object(detect, "list_devices", return_value=self.make_inventory(ob)):
            with self.assertRaisesRegex(RuntimeError, "timestamp mismatch"):
                next(detect.camera_frames("HEAD_TEST"))
        self.assertEqual(state.aligned, 0)
        self.assertEqual(state.stopped, 1)

    def test_color_only_has_no_fake_depth(self):
        ob, state = fake_sdk()
        with patch.object(detect, "list_devices", return_value=self.make_inventory(ob)):
            gen = detect.camera_frames("HEAD_TEST", color_only=True)
            frame = next(gen)
            gen.close()
        self.assertIsNone(frame["depth_mm"])
        self.assertIsNone(frame["calibration"])
        self.assertFalse(state.sync)
        self.assertEqual(len(state.streams), 1)

    def test_60_fps_requests_both_exact_streams(self):
        ob, state = fake_sdk()
        with patch.object(detect, "list_devices", return_value=self.make_inventory(ob)):
            frames = detect.camera_frames(None, profile_name="848x480@60")
            next(frames)
            frames.close()
        self.assertEqual(
            state.profile_requests,
            [
                ("color", 848, 480, "MJPG", 60),
                ("depth", 848, 480, "Y16", 60),
            ],
        )

    def test_unavailable_60_fps_profile_does_not_fall_back(self):
        for kind, message in [
            ("color", "supported 848x480@60 RGB"),
            ("depth", "848x480@60 Y16 depth"),
        ]:
            with self.subTest(kind=kind):
                ob, state = fake_sdk(unavailable_kind=kind)
                with patch.object(detect, "list_devices", return_value=self.make_inventory(ob)):
                    with self.assertRaisesRegex(RuntimeError, message):
                        next(detect.camera_frames(None, profile_name="848x480@60"))
                self.assertEqual(state.default_requests, [])
                self.assertEqual(state.started, 0)

    def test_ambiguous_camera_fails_before_opening_a_stream(self):
        ob, state = fake_sdk()
        ob, context, inventory = self.make_inventory(ob)
        inventory.append((object(), {"name": "Orbbec Gemini 335L", "serial": "OTHER"}))
        with patch.object(detect, "list_devices", return_value=(ob, context, inventory)):
            with self.assertRaisesRegex(RuntimeError, "Cannot uniquely select"):
                next(detect.camera_frames(None))
        self.assertEqual(state.started, 0)


class ExportTests(unittest.TestCase):
    def test_offline_writes_only_explicit_text_exports(self):
        image = np.zeros((6, 8, 3), dtype=np.uint8)
        model = Mock(provider="fake")
        model.predict.side_effect = lambda *_: (
            [{"class_id": 0, "class_name": "pipe", "confidence": 0.9, "xyxy": [0, 0, 7, 5]}],
            1.5,
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_args = ["--image", str(root / "image.jpg"), "--headless"]
            with (
                patch.object(detect, "Detector", return_value=model),
                patch.object(detect.signal, "signal"),
                patch.object(detect.cv2, "imread", return_value=image),
                patch.object(detect.cv2, "imencode") as encode,
            ):
                detect.main(input_args)
                self.assertEqual(list(root.iterdir()), [])
                detect.main([*input_args, "--output", str(root)])
                encode.assert_not_called()
            (output,) = root.iterdir()
            self.assertEqual(
                {path.name for path in output.iterdir()},
                {"centers.csv", "detections.jsonl", "summary.json"},
            )
            result = json.loads((output / "detections.jsonl").read_text(encoding="utf-8"))
            self.assertIsNone(result["detections"][0]["xyz_camera_mm"])
        self.assertEqual(model.close.call_count, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
