"""ROS 2 bridge from fdpose observations to A7-frame TCP candidates.

This node publishes candidates and can run read-only IK checks. It deliberately
contains no arm enable, move, streaming, or gripper calls.
"""

from __future__ import annotations

import math

import rclpy
from geometry_msgs.msg import PoseStamped
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

from .geometry import (
    multiply,
    pose_to_transform,
    quaternion_to_zyx_euler,
    transform_to_pose,
    validate_transform,
)
from .ik_check import check_ik


class PoseToArmBridge(Node):
    def __init__(self) -> None:
        super().__init__("pipe_sorting_pose_bridge")
        self.declare_parameter("pose_topic", "/fdpose/pose")
        self.declare_parameter("candidate_topic", "/pipe_sorting/candidate_tcp")
        self.declare_parameter("target_topic", "/pipe_sorting/target_base")
        self.declare_parameter("status_topic", "/pipe_sorting/status")
        self.declare_parameter("base_frame", "Base_Link")
        self.declare_parameter("expected_camera_frame", "")
        # rclpy infers BYTE_ARRAY from [] and otherwise rejects calibrated double arrays.
        self.declare_parameter("base_from_camera", [], ParameterDescriptor(dynamic_typing=True))
        self.declare_parameter("target_from_tcp", [], ParameterDescriptor(dynamic_typing=True))
        self.declare_parameter("calibration_validated", False)
        self.declare_parameter("max_pose_age_sec", 0.5)
        self.declare_parameter("future_stamp_tolerance_sec", 0.05)
        self.declare_parameter("arm_ik_precheck", False)
        self.declare_parameter("can_interface", "")
        self.declare_parameter("arm_tcp_offset_m", [], ParameterDescriptor(dynamic_typing=True))
        self.declare_parameter("max_joint_delta_rad", 0.5)
        self.declare_parameter("max_feedback_age_sec", 0.25)
        self.declare_parameter("ik_check_rate_hz", 2.0)

        if not self.get_parameter("calibration_validated").value:
            raise RuntimeError("Refusing to start: calibration_validated must be true after field calibration.")
        self._camera_frame = str(self.get_parameter("expected_camera_frame").value)
        self._base_frame = str(self.get_parameter("base_frame").value)
        if not self._camera_frame or self._camera_frame.startswith("REPLACE_"):
            raise RuntimeError("expected_camera_frame must match fdpose's observed PoseStamped frame_id.")
        if not self._base_frame:
            raise RuntimeError("base_frame must be the A7 SDK's calibrated URDF base frame.")
        if self._base_frame != "Base_Link":
            raise RuntimeError("base_frame must be Base_Link to match grasp_observation")
        self._base_from_camera = validate_transform(
            self.get_parameter("base_from_camera").value, name="base_from_camera"
        )
        self._target_from_tcp = validate_transform(
            self.get_parameter("target_from_tcp").value, name="target_from_tcp"
        )
        self._max_pose_age_ns = self._positive_seconds("max_pose_age_sec")
        self._future_tolerance_ns = self._positive_seconds("future_stamp_tolerance_sec")
        self._max_joint_delta = float(self.get_parameter("max_joint_delta_rad").value)
        self._max_feedback_age = float(self.get_parameter("max_feedback_age_sec").value)
        if not math.isfinite(self._max_joint_delta) or self._max_joint_delta <= 0:
            raise RuntimeError("max_joint_delta_rad must be finite and positive")
        if not math.isfinite(self._max_feedback_age) or self._max_feedback_age <= 0:
            raise RuntimeError("max_feedback_age_sec must be finite and positive")

        self._latest_target: tuple[tuple[float, ...], int] | None = None
        self._arm = None
        self._pose_factory = None
        if self.get_parameter("arm_ik_precheck").value:
            can_interface = str(self.get_parameter("can_interface").value)
            tcp_offset = self.get_parameter("arm_tcp_offset_m").value
            if not can_interface:
                raise RuntimeError("arm_ik_precheck requires an explicitly verified can_interface.")
            if len(tcp_offset) != 3 or not all(math.isfinite(float(x)) for x in tcp_offset):
                raise RuntimeError("arm_ik_precheck requires calibrated arm_tcp_offset_m [x, y, z] in metres.")
            from linkerbot_arm import A7, Pose

            self._pose_factory = Pose.from_list

            self._arm = A7(
                side="right",
                interface_name=can_interface,
                tcp_offset=[float(value) for value in tcp_offset],
                world_frame="urdf",
            )

        # A best-effort reader matches either best-effort or reliable fdpose
        # publishers; depth=1 keeps the stream focused on the newest observation.
        input_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        output_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self._candidate_pub = self.create_publisher(
            PoseStamped, str(self.get_parameter("candidate_topic").value), output_qos
        )
        self._target_pub = self.create_publisher(
            PoseStamped, str(self.get_parameter("target_topic").value), output_qos
        )
        self._status_pub = self.create_publisher(
            String, str(self.get_parameter("status_topic").value), 10
        )
        self._pose_group = ReentrantCallbackGroup()
        self._ik_group = MutuallyExclusiveCallbackGroup()
        self._subscription = self.create_subscription(
            PoseStamped,
            str(self.get_parameter("pose_topic").value),
            self._on_pose,
            input_qos,
            callback_group=self._pose_group,
        )
        if self._arm is not None:
            rate_hz = float(self.get_parameter("ik_check_rate_hz").value)
            if not math.isfinite(rate_hz) or rate_hz <= 0:
                raise RuntimeError("ik_check_rate_hz must be finite and positive")
            self._ik_timer = self.create_timer(
                1.0 / rate_hz, self._check_latest_ik, callback_group=self._ik_group
            )
        self.get_logger().warning(
            "Read-only bridge active: motion and gripper control are disabled; "
            "a moving-belt interception is not implemented."
        )

    def _positive_seconds(self, name: str) -> int:
        value = float(self.get_parameter(name).value)
        if not math.isfinite(value) or value <= 0:
            raise RuntimeError(f"{name} must be finite and positive")
        return int(value * 1_000_000_000)

    def _status(self, text: str) -> None:
        message = String()
        message.data = text
        self._status_pub.publish(message)

    def _age_status(self, stamp_ns: int, now_ns: int) -> str | None:
        if stamp_ns <= 0:
            return "rejected:zero_pose_stamp"
        delta = now_ns - stamp_ns
        if delta > self._max_pose_age_ns:
            return "rejected:stale_pose"
        if delta < -self._future_tolerance_ns:
            return "rejected:pose_stamp_from_future_or_clock_mismatch"
        return None

    def _on_pose(self, message: PoseStamped) -> None:
        stamp_ns = message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec
        age_status = self._age_status(stamp_ns, self.get_clock().now().nanoseconds)
        if age_status:
            self._status(age_status)
            return
        if message.header.frame_id != self._camera_frame:
            self._status(f"rejected:camera_frame_mismatch:{message.header.frame_id}")
            return
        try:
            camera_from_target = pose_to_transform(
                (message.pose.position.x, message.pose.position.y, message.pose.position.z),
                (
                    message.pose.orientation.x,
                    message.pose.orientation.y,
                    message.pose.orientation.z,
                    message.pose.orientation.w,
                ),
            )
            base_from_target = multiply(self._base_from_camera, camera_from_target)
            base_from_tcp = multiply(base_from_target, self._target_from_tcp)
            position, quaternion = transform_to_pose(base_from_tcp)
        except (TypeError, ValueError, OverflowError) as error:
            self._status(f"rejected:invalid_pose:{error}")
            return

        for publisher, (xyz, xyzw) in (
            (self._target_pub, transform_to_pose(base_from_target)),
            (self._candidate_pub, (position, quaternion)),
        ):
            output = PoseStamped()
            output.header.stamp.sec = message.header.stamp.sec
            output.header.stamp.nanosec = message.header.stamp.nanosec
            output.header.frame_id = self._base_frame
            output.pose.position.x, output.pose.position.y, output.pose.position.z = xyz
            (output.pose.orientation.x, output.pose.orientation.y,
             output.pose.orientation.z, output.pose.orientation.w) = xyzw
            publisher.publish(output)
        self._latest_target = (
            position + quaternion_to_zyx_euler(quaternion), stamp_ns
        )
        if self._arm is None:
            self._status("candidate_only:motion_disabled;requires_conveyor_intercept_and_grasp_validation")

    def _check_latest_ik(self) -> None:
        if self._latest_target is None or self._arm is None:
            return
        target_pose, stamp_ns = self._latest_target
        now_ns = self.get_clock().now().nanoseconds
        age_status = self._age_status(stamp_ns, now_ns)
        if age_status:
            self._status(age_status.replace("rejected:", "ik_skipped:"))
            return
        try:
            feedback = self._arm.get_feedback()
            if not feedback.is_fresh(self._max_feedback_age):
                self._status("ik_skipped:arm_feedback_stale_or_incomplete")
                return
            result = check_ik(
                self._arm,
                target_pose,
                max_joint_delta_rad=self._max_joint_delta,
                pose_factory=self._pose_factory,
            )
        except Exception as error:  # Hardware and solver errors are report-only.
            self._status(f"ik_error:{type(error).__name__}:{error}")
            return
        if result.reachable:
            self._status(
                f"{result.reason}:max_joint_delta_rad={result.max_joint_delta_rad:.4f};"
                f"position_error_mm={result.position_error_m * 1000:.3f};"
                f"rotation_error_rad={result.rotation_error_rad:.5f}"
            )
        else:
            self._status(
                f"{result.reason}:max_joint_delta_rad={result.max_joint_delta_rad}"
            )

    def destroy_node(self):
        if self._arm is not None:
            try:
                self._arm.close()
            finally:
                self._arm = None
        self._pose_factory = None
        return super().destroy_node()


def main(args=None) -> int:
    rclpy.init(args=args)
    node = None
    exit_code = 0
    try:
        node = PoseToArmBridge()
        executor = MultiThreadedExecutor(num_threads=2)
        executor.add_node(node)
        executor.spin()
    except (RuntimeError, ValueError) as error:
        print(f"pipe_sorting: {error}")
        exit_code = 1
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
