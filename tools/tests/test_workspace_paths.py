"""Offline path checks. No real device SDK, camera process or ROS setup is loaded."""

import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import grasp_camera
import foundationpose_grasp
import grasp_pipe
import plan_pipe_grasp as planner
import workspace_sdk


class WorkspacePathsTests(unittest.TestCase):
    def test_visual_mapping_uses_bundled_object_and_cad(self):
        obj = json.loads(planner.DEFAULT_OBJECT.read_text(encoding="utf-8"))
        config = foundationpose_grasp.load_config(obj)
        self.assertEqual(config["object_id"], "dn110mm-U009")
        self.assertEqual(config["class_id"], 5)
        with self.assertRaisesRegex(FileNotFoundError, "Missing FoundationPose dependency"):
            foundationpose_grasp.check_workspace(ROOT / "missing-interpreter", obj)

    def test_grasp_defaults_ignore_launch_directory_and_legacy_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            legacy = Path(tmp) / "dn110mm-U009_grasp_library"
            legacy.mkdir()
            (legacy / "library.json").write_text("{}")
            with patch.dict(os.environ, {}, clear=True):
                previous = Path.cwd()
                try:
                    os.chdir(tmp)
                    for module in (planner, grasp_pipe):
                        args = module.parse_args([])
                        self.assertEqual(
                            args.foundationpose_python, ROOT / ".venvs/fdpose-unified/bin/python"
                        )
                        self.assertEqual(args.calibration, ROOT / "camera_calibration/calibration.json")
                        self.assertEqual(
                            args.library, ROOT / "conveyor_grasp_bundle/grasp_library/library.json"
                        )
                        self.assertEqual(args.object, args.library.with_name("object.json"))
                    old = "dn110mm-U009_grasp_library/library.json"
                    self.assertEqual(planner.resolve_grasp_data_path(old, "library"), args.library)
                    with self.assertRaises(FileNotFoundError):
                        planner.resolve_grasp_data_path("missing/library.json", "library")
                finally:
                    os.chdir(previous)

    def test_camera_overlay_and_explicit_override(self):
        overlay = ROOT / "vision/foundationpose/install/local_setup.bash"
        for env, expected in [
            ({}, overlay),
            ({"FDPOSE_ORBBEC_SETUP": "custom.bash"}, Path("custom.bash")),
        ]:
            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(Path, "is_file", return_value=True),
                patch.object(os, "execvpe") as execute,
            ):
                grasp_camera.prepare_environment()
                self.assertEqual(execute.call_args.args[1][5], str(expected))

    def test_sdk_prefers_project_and_refuses_missing_or_cached_foreign_sources(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(sys, "path", sys.path.copy()),
            patch.object(workspace_sdk, "VENDOR", Path(tmp) / "third_party"),
            patch.dict(sys.modules),
        ):
            local = workspace_sdk.VENDOR
            external = Path(tmp) / "external"
            foreign = external / "linkerbot_arm/__init__.py"
            foreign.parent.mkdir(parents=True)
            foreign.touch()
            sys.path.insert(0, str(external))
            for key, checkout in workspace_sdk.SOURCES.items():
                sys.modules.pop(f"linkerbot_{key}", None)
                package = local / checkout / "src" / f"linkerbot_{key}"
                package.mkdir(parents=True)
                (package / "__init__.py").touch()
            for device in ("arm", "hand"):
                workspace_sdk.use_sdk(device)
            for key in workspace_sdk.SOURCES:
                origin = importlib.util.find_spec(f"linkerbot_{key}").origin
                self.assertTrue(Path(origin).is_relative_to(local))
            spec = importlib.util.spec_from_file_location("linkerbot_arm", foreign)
            sys.modules["linkerbot_arm"] = importlib.util.module_from_spec(spec)
            with self.assertRaises(ImportError):
                workspace_sdk.use_sdk("arm")
            with patch.object(workspace_sdk, "VENDOR", Path(tmp) / "missing"):
                with self.assertRaisesRegex(ImportError, "fetch_vendor_deps"):
                    workspace_sdk.use_sdk("arm")
