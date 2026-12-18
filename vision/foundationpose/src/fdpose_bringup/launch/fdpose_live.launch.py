"""Launch the FoundationPose live pose app against the Orbbec Gemini, desktop or headless."""

import os
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration


def _pose_process(context):
    def option(name):
        return LaunchConfiguration(name).perform(context)

    root = Path(option("project_root")).resolve()
    launcher = root / "scripts/run_live.sh"
    if not launcher.is_file():
        raise RuntimeError(
            f"Set project_root to the fdpose checkout (launcher missing under {root})."
        )
    environment = {"FDPOSE_ROOT": str(root)}
    if python := option("python"):
        environment["FDPOSE_PYTHON"] = python
    flags = [
        "--camera-namespace",
        option("camera_namespace"),
        "--serial",
        option("serial"),
        "--part",
        option("part"),
        "--orientation-mode",
        option("orientation_mode"),
        "--ros-pose-topic",
        option("pose_topic"),
        "--frames",
        option("frames"),
    ]
    if output := option("output"):
        flags.extend(("--output", output))
    return [
        ExecuteProcess(
            cmd=["bash", str(launcher), "--pose-only", *flags],
            cwd=str(root),
            additional_env=environment,
            output="screen",
        )
    ]


def generate_launch_description():
    project_root = os.environ.get("FDPOSE_ROOT")
    project_arg = (
        DeclareLaunchArgument("project_root", default_value=project_root)
        if project_root
        else DeclareLaunchArgument("project_root")
    )
    return LaunchDescription(
        [
            project_arg,
            DeclareLaunchArgument(
                "python", default_value="", description="Optional Conda Python path"
            ),
            DeclareLaunchArgument("camera_namespace", default_value="/gemini"),
            DeclareLaunchArgument("serial"),
            DeclareLaunchArgument("part", default_value="dn110_u031"),
            DeclareLaunchArgument(
                "orientation_mode",
                default_value="raw",
                description="axis-stable for pipe axes; roll is unobserved",
            ),
            DeclareLaunchArgument("output", default_value=""),
            DeclareLaunchArgument("pose_topic", default_value="/fdpose_dn110/pose"),
            DeclareLaunchArgument("frames", default_value="60"),
            OpaqueFunction(function=_pose_process),
        ]
    )
