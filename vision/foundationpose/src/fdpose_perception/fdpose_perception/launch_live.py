"""Start an Orbbec ROS driver and run the fdpose application."""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[3]
CAMERA_MODULE = "fdpose_perception.camera_check"
POSE_MODULE = "fdpose_perception.live_pose"


def _check_ros():
    if shutil.which("ros2") is None:
        raise RuntimeError("Source your ROS 2 and Orbbec environments first (ros2 was not found).")
    result = subprocess.run(
        ["ros2", "pkg", "prefix", "orbbec_camera"], capture_output=True, text=True, timeout=15
    )
    if result.returncode:
        raise RuntimeError("Source an environment with the Orbbec ROS 2 driver (orbbec_camera).")
    try:
        import rclpy  # noqa: F401
        from orbbec_camera_msgs.srv import GetDeviceInfo  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            f"ROS Python imports failed in {sys.executable}. "
            "Use the Python ABI of the sourced ROS installation."
        ) from exc
    print(f"Orbbec ROS 2: {result.stdout.strip()} | Python: {sys.executable}", flush=True)


def _check_pose(pose_args, headless):
    import torch

    from fdpose_perception.live_pose import parse_args

    args = parse_args(["--serial", "preflight", *pose_args])
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the active PyTorch environment.")
    sys.path.insert(0, str(args.foundationpose.resolve()))
    from estimater import mycpp

    if mycpp is None or not hasattr(mycpp, "cluster_poses"):
        raise RuntimeError("Build the FoundationPose mycpp extension for the active Python ABI.")
    required_assets = [
        ROOT / "third_party/sam2/sam2/build_sam.py",
        args.foundationpose / "weights/2024-01-11-20-02-45/model_best.pth",
    ]
    if args.refine_backend == "tensorrt":
        required_assets.append(args.refine_engine)
    else:
        required_assets.append(args.foundationpose / "weights/2023-10-28-18-33-37/model_best.pth")
    for path in required_assets:
        if not path.is_file():
            raise FileNotFoundError(f"Missing deployment asset: {path}")
    import hydra  # noqa: F401
    import iopath  # noqa: F401

    if args.detector == "yolo":
        from fdpose_perception.adapters.detector import TargetDetector

        detector = TargetDetector(
            args.weights,
            args.class_id,
            args.class_name,
            classifier=args.classifier,
            classifier_meta=args.classifier_meta,
            classifier_threshold=args.classifier_threshold,
            yolo_confidence=args.yolo_confidence,
            edge_margin=args.edge_margin,
        )
        detector.close()
    if not headless and os.environ.get("DISPLAY"):
        import tkinter  # noqa: F401
        from PIL import ImageTk  # noqa: F401
    print(f"Ready: CUDA {torch.cuda.get_device_name()}, {args.detector}, {args.part}", flush=True)


def _wait_for_camera(process, service):
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Orbbec driver exited ({process.returncode}); see the run log.")
        try:
            discovered = subprocess.run(
                ["ros2", "service", "list", "--no-daemon", "--spin-time", "2"],
                capture_output=True,
                text=True,
                timeout=6,
            )
        except subprocess.TimeoutExpired:
            continue
        if service in discovered.stdout.splitlines():
            return
        time.sleep(1)
    raise RuntimeError(f"Timed out waiting for {service}; see the run log.")


@contextmanager
def _camera(serial, name, width, height):
    command = [
        "ros2",
        "launch",
        "orbbec_camera",
        "gemini_330_series.launch.py",
        f"camera_name:={name}",
        f"serial_number:={serial}",
        f"color_width:={width}",
        f"color_height:={height}",
        "color_fps:=30",
        f"depth_width:={width}",
        f"depth_height:={height}",
        "depth_fps:=30",
        # The Orbbec default profile publishes reliably.
        "color_qos:=default",
        "color_qos_depth:=5",
        "depth_qos:=default",
        "depth_qos_depth:=5",
        "depth_registration:=true",
        "align_mode:=SW",
        "enable_frame_sync:=true",
        "frame_aggregate_mode:=full_frame",
        "enable_depth_scale:=true",
        "enable_point_cloud:=false",
        "publish_tf:=false",
        "trigger_out_enabled:=false",
    ]
    print(f"Orbbec {serial} | /{name} | {width}x{height} @ 30 FPS", flush=True)
    process = subprocess.Popen(command, start_new_session=True)
    try:
        _wait_for_camera(process, f"/{name}/get_device_info")
        yield
    finally:
        for signum, timeout in ((signal.SIGINT, 5), (signal.SIGTERM, 3), (signal.SIGKILL, 3)):
            try:
                os.killpg(process.pid, signum)
            except ProcessLookupError:
                break
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                continue
            # Wait through the escalation if the launch process exited but left children.
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                break
        process.wait()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Additional pose options are forwarded to live_pose "
            "(e.g. --part, --output, --frames, --detector roi-sam2)."
        ),
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check", action="store_true", help="Check the deployment without opening a camera."
    )
    mode.add_argument(
        "--camera-test", action="store_true", help="Read ten aligned RGB-D pairs without models."
    )
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--serial", default=os.environ.get("ORBBEC_SERIAL"))
    parser.add_argument("--camera-namespace", default="/gemini")
    parser.add_argument("--detector", choices=("yolo", "roi-sam2"))
    args, pose_options = parser.parse_known_args(argv)
    if not args.check and (not args.serial or not args.serial.strip()):
        parser.error("specify --serial or ORBBEC_SERIAL")
    if not re.fullmatch(r"/[A-Za-z][A-Za-z0-9_]*", args.camera_namespace):
        parser.error("--camera-namespace must be a single absolute ROS name (e.g. /gemini)")
    if args.camera_test and (pose_options or args.detector):
        parser.error("--camera-test does not take pose options")
    if args.headless and "--show" in pose_options:
        parser.error("--headless and --show cannot be combined")
    os.environ["FDPOSE_ROOT"] = str(ROOT)
    os.environ.setdefault("MPLBACKEND", "Agg")
    pose_args = [
        "--part",
        os.getenv("FDPOSE_PART", "dn110_u031"),
        "--orientation-mode",
        "axis-stable",
        "--frames",
        "0",
    ]
    if not args.headless and os.environ.get("DISPLAY"):
        pose_args.append("--show")
    if args.detector:
        pose_args.extend(("--detector", args.detector))
    if args.check and args.detector == "roi-sam2":
        # The discarded ROI is only used to validate the headless parser during preflight.
        pose_args.extend(("--target-roi", "0", "0", "1", "1"))
    pose_args.extend(pose_options)
    try:
        _check_ros()
        if args.check:
            _check_pose(pose_args, args.headless)
            return 0
        if args.camera_test:
            from fdpose_perception import camera_check  # noqa: F401

            command = [
                sys.executable,
                "-u",
                "-B",
                "-m",
                CAMERA_MODULE,
                args.serial,
                "--camera-namespace",
                args.camera_namespace,
            ]
        else:
            from fdpose_perception.live_pose import parse_args

            pose_args += ["--serial", args.serial, "--camera-namespace", args.camera_namespace]
            parse_args(pose_args)
            command = [sys.executable, "-u", "-B", "-m", POSE_MODULE, *pose_args]
        width, height = (
            int(os.getenv(name, default))
            for name, default in (("ORBBEC_WIDTH", "640"), ("ORBBEC_HEIGHT", "480"))
        )
        if width < 1 or height < 1:
            raise ValueError("ORBBEC_WIDTH and ORBBEC_HEIGHT must be positive")
        with _camera(args.serial, args.camera_namespace[1:], width, height):
            status = subprocess.run(command).returncode
        return status if status >= 0 else 128 - status
    except (OSError, ValueError, RuntimeError, ImportError, subprocess.TimeoutExpired) as exc:
        print(f"fdpose: {exc}", file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda _sig, _frame: sys.exit(143))
    raise SystemExit(main())
