"""Regression checks for camera startup, reuse and cleanup on planner failure."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import camera_view
import grasp_camera
import grasp_pipe
import plan_pipe_grasp


class GraspCameraTests(unittest.TestCase):
    def test_ready_publishers_allow_existing_driver(self):
        node = Mock()
        node.count_publishers.return_value = 1
        grasp_camera.wait_for_driver(node, None, "/gemini", 1, None)
        self.assertEqual(node.count_publishers.call_count, 4)

    def test_failed_driver_reports_log_path(self):
        node = Mock()
        node.count_publishers.return_value = 0
        driver = Mock(returncode=3)
        driver.poll.return_value = 3
        with self.assertRaisesRegex(RuntimeError, "camera.log"):
            grasp_camera.wait_for_driver(node, driver, "/gemini", 1, "camera.log")

    def test_timeout_reports_domain_and_publishers(self):
        node = Mock()
        node.count_publishers.return_value = 0
        with patch.object(grasp_camera.time, "monotonic", side_effect=[0, 2]), \
             patch.dict(grasp_camera.os.environ, {"ROS_DOMAIN_ID": "117"}):
            with self.assertRaisesRegex(TimeoutError, "ROS_DOMAIN_ID=117"):
                grasp_camera.wait_for_driver(node, None, "/gemini", 1, None)

    def test_driver_log_redirection(self):
        args = SimpleNamespace(camera_name="gemini", serial="camera", width=640, height=480, fps=30)
        with patch.object(camera_view.subprocess, "Popen") as launch:
            camera_view._launch_driver(args, log=sys.stdout)
        self.assertEqual(launch.call_args.args[0][3], "gemini_330_series.launch.py")
        self.assertIs(launch.call_args.kwargs["stdout"], sys.stdout)
        self.assertTrue(launch.call_args.kwargs["start_new_session"])

    def test_both_entrypoints_close_camera_session_after_failure(self):
        for module, call, inner in [(plan_pipe_grasp, lambda: plan_pipe_grasp.main([]), "run_plan"),
                                    (grasp_pipe, lambda: grasp_pipe.run(grasp_pipe.parse_args([])), "run_grasp")]:
            closed = Mock()

            @contextmanager
            def session(args):
                try:
                    yield
                finally:
                    closed()

            with self.subTest(module=module.__name__), \
                 patch.object(grasp_camera, "session", side_effect=session), \
                 patch.object(module, inner, side_effect=RuntimeError("test failure")):
                with self.assertRaisesRegex(RuntimeError, "test failure"):
                    call()
                closed.assert_called_once()


if __name__ == "__main__":
    unittest.main()
