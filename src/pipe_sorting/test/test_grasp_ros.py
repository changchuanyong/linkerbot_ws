"""Exercise synthetic fdpose observations through DDS, the bridge and the observer."""

import math
import json
import multiprocessing
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

try:
    import rclpy
    from geometry_msgs.msg import PoseStamped
except ImportError:
    rclpy = None


def _publish_fixture(prefix, height, ready, stop):
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from pipe_sorting.pose_bridge import PoseToArmBridge

    def translation(x, y, z):
        return [1., 0., 0., x, 0., 1., 0., y, 0., 0., 1., z, 0., 0., 0., 1.]

    parameters = {
        "calibration_validated": "true",
        "expected_camera_frame": "fixture_optical",
        "base_from_camera": translation(.10, -.15, .20),
        "target_from_tcp": translation(.04, .02, -.03),
        "arm_ik_precheck": "false",
        "pose_topic": prefix + "/pose",
        "target_topic": prefix + "/target",
        "candidate_topic": prefix + "/tcp",
        "status_topic": prefix + "/status",
    }
    args = ["--ros-args"]
    for key, value in parameters.items():
        args.extend(["-p", f"{key}:={value}"])
    rclpy.init(args=args)
    bridge = PoseToArmBridge()
    source = Node("synthetic_fdpose")
    output = source.create_publisher(PoseStamped, parameters["pose_topic"], 5)

    def publish():
        z = height.value
        if math.isnan(z):
            return
        pose = PoseStamped()
        pose.header.frame_id = "fixture_optical"
        pose.header.stamp = source.get_clock().now().to_msg()
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = .20, .11, z
        pose.pose.orientation.w = 1.
        output.publish(pose)

    source.create_timer(.025, publish)
    executor = SingleThreadedExecutor()
    executor.add_node(bridge)
    executor.add_node(source)
    ready.set()
    try:
        while not stop.is_set():
            executor.spin_once(timeout_sec=.1)
    finally:
        executor.shutdown()
        source.destroy_node()
        bridge.destroy_node()
        rclpy.shutdown()


@unittest.skipIf(rclpy is None, "ROS 2 rclpy and geometry_msgs are required")
class GraspRosTests(unittest.TestCase):
    def test_stationary_target_and_verified_lift(self):
        from pipe_sorting.grasp_observation import GraspObserver

        # The synthetic publisher and bridge live in a separate ROS process,
        # as they do when the observer starts and stops via the hardware CLI.
        isolation = {"ROS_LOCALHOST_ONLY": "1", "ROS_DOMAIN_ID": str(67 + os.getpid() % 30)}
        prefix = "/test_pick_" + uuid4().hex
        with patch.dict(os.environ, isolation):
            context = multiprocessing.get_context("spawn")
            height = context.Value("d", .5)
            ready, stop = context.Event(), context.Event()
            source = context.Process(target=_publish_fixture, args=(prefix, height, ready, stop))
            source.start()
            try:
                self.assertTrue(ready.wait(8), "synthetic ROS source and bridge failed to start")
                config = {
                    "candidate_topic": prefix + "/tcp",
                    "target_topic": prefix + "/target",
                    "min_lift_m": .05,
                    # DDS re-discovery under full-suite load can exceed 2s.
                    "timeout_sec": 5.,
                }
                with GraspObserver(config, commanded_lift_m=.07) as observer:
                    target = observer.acquire()
                    for actual, expected in zip(target, (.34, -.02, .67, 0., 0., 0.), strict=True):
                        self.assertAlmostEqual(actual, expected)
                    observer.check_target()
                    refreshed = observer.refresh_target()
                    for actual, expected in zip(refreshed["target_sdk_pose"], target, strict=True):
                        self.assertAlmostEqual(actual, expected)
                    with self.assertRaises((RuntimeError, TimeoutError)):
                        observer.verify_lift()
                    height.value = .57
                    with self.assertRaises((RuntimeError, TimeoutError)):
                        observer.check_target()
                    evidence = observer.verify_lift()
                    self.assertAlmostEqual(evidence["lift_m"], .07)
                    self.assertAlmostEqual(evidence["lateral_drift_m"], 0.)
                    with self.assertRaises(RuntimeError):
                        observer.verify_return()
                    height.value = .5
                    returned = observer.verify_return()
                    self.assertAlmostEqual(returned["position_error_m"], 0.)
                    height.value = math.nan
                    with self.assertRaises((RuntimeError, TimeoutError)):
                        observer.verify_lift()
                self._exercise_hardware_entry(config, height)
            finally:
                stop.set()
                source.join(3)
                if source.is_alive():
                    source.terminate()
                    source.join(3)
                self.assertEqual(source.exitcode, 0, "synthetic ROS publisher exited abnormally")

    def _exercise_hardware_entry(self, observation, height):
        """Run the production command path, substituting devices at the CAN boundary."""
        from pipe_sorting.grasp import run_hardware
        from pipe_sorting.hardware_grasp import HardwareBackend
        from test_hardware_grasp import Arm, Hand, CONFIG, OPEN, CLOSED

        arm, hand = Arm(time), Hand()
        arm.angles = [.34, -.02, .69, 0., 0., 0., 0.]
        height.value = .5
        move = arm.move_j

        def move_with_pipe(joints, *, blocking):
            move(joints, blocking=blocking)
            if hand.holding:
                height.value = .5 + joints[2] - .67

        arm.move_j = move_with_pipe

        def connect(backend):
            backend.arm, backend.hand = arm, hand
            backend._pose_factory = list
            backend._check_enabled = Mock()

        profile = {
            "stationary_fixture_validated": True,
            "hardware": dict(CONFIG, lift_height_m=.07, stage_timeout_s=5.),
            "observation": observation,
        }
        with tempfile.TemporaryDirectory() as tmp, patch.object(HardwareBackend, "_connect", connect):
            path = Path(tmp) / "grasp.json"
            path.write_text(json.dumps(profile), encoding="utf-8")
            self.assertEqual(run_hardware(path, False)["outcome"], "preflight_only")
            self.assertFalse(arm.moves or hand.cmds)
            report = run_hardware(path, True)
        self.assertEqual(report["outcome"], "verified")
        self.assertAlmostEqual(report["evidence"]["verify_object_lift"]["lift_m"], .07)
        self.assertAlmostEqual(report["evidence"]["verify_object_return"]["position_error_m"], 0.)
        self.assertEqual(hand.cmds, [OPEN, CLOSED, OPEN])
