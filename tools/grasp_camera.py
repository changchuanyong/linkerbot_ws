"""ROS environment and owned Orbbec driver lifecycle for grasp entry points."""
from contextlib import contextmanager
import os
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import camera_view
from calibration.calibration_acceptance import verify_camera


def prepare_environment():
    """Re-exec with ROS library paths set before importing native ROS modules."""
    if os.environ.get("LINKERBOT_GRASP_ROS_READY") == "1":
        return
    ros_setup = Path(os.environ.get("FDPOSE_ROS_SETUP", "/opt/ros/jazzy/setup.bash"))
    default_overlay = Path(__file__).resolve().parents[1] / "vision/foundationpose/install/local_setup.bash"
    overlay = Path(os.environ.get("FDPOSE_ORBBEC_SETUP") or default_overlay)
    for setup in (ros_setup, overlay):
        if not setup.is_file():
            raise FileNotFoundError(f"ROS camera setup not found: {setup}")
    script = ('source "$1" || exit; source "$2" || exit; shift 2; '
              'export LINKERBOT_GRASP_ROS_READY=1; exec "$@"')
    os.execvpe("bash", ["bash", "-c", script, "grasp-camera",
                       str(ros_setup), str(overlay), sys.executable, *sys.argv], os.environ)


def add_arguments(parser):
    parser.add_argument("--serial", default=os.environ.get("ORBBEC_SERIAL", "CP2166Y00090"))
    parser.add_argument("--no-launch-driver", action="store_true",
                        help="Only attach to an existing camera driver")
    parser.add_argument("--camera-startup-timeout", type=float, default=45.,
                        help="Maximum seconds to start the camera driver")
    parser.add_argument("--width", type=int, default=848)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)


def wait_for_driver(node, driver, namespace, timeout, log_path):
    deadline = time.monotonic() + timeout
    topics = [f"{namespace}/{kind}/{suffix}" for kind in ("color", "depth")
              for suffix in ("image_raw", "camera_info")]
    while time.monotonic() < deadline:
        if all(node.count_publishers(topic) for topic in topics):
            return
        if driver is not None and driver.poll() is not None:
            raise RuntimeError(f"Orbbec driver exited ({driver.returncode}); log={log_path}")
        time.sleep(.1)
    publishers = {topic: node.count_publishers(topic) for topic in topics}
    raise TimeoutError(f"Camera driver startup timed out; publishers={publishers}; "
                       f"ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID', '0')}; log={log_path}")


@contextmanager
def session(args):
    import rclpy

    if (not math.isfinite(args.camera_startup_timeout) or args.camera_startup_timeout <= 0
            or min(args.width, args.height, args.fps) <= 0):
        raise ValueError("Camera startup timeout, dimensions and FPS must be positive")
    context = rclpy.context.Context()
    rclpy.init(context=context)
    node = None
    driver = None
    log = None
    try:
        node = rclpy.create_node("linkerbot_grasp_camera_startup", context=context,
                                enable_rosout=False)
        namespace = "/" + args.camera_name.strip("/")
        existing = any(name.startswith(namespace + "/") for name, _ in node.get_topic_names_and_types())
        # Allow discovery to find an already-running driver before opening USB.
        deadline = time.monotonic() + 2.
        while not existing and time.monotonic() < deadline:
            time.sleep(.1)
            existing = any(name.startswith(namespace + "/") for name, _ in node.get_topic_names_and_types())
        log_path = None
        if existing or args.no_launch_driver:
            print(f"[camera] attaching to {namespace}; ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID', '0')}", flush=True)
        else:
            log_dir = Path(__file__).resolve().parent / "log"
            log_dir.mkdir(exist_ok=True)
            log_path = log_dir / f"camera-{time.time_ns()}.log"
            log = log_path.open("w", encoding="utf-8")
            driver = camera_view._launch_driver(SimpleNamespace(
                camera_name=args.camera_name, serial=args.serial,
                width=args.width, height=args.height, fps=args.fps), log=log)
            print(f"[camera] driver log={log_path}; ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID', '0')}", flush=True)
        wait_for_driver(node, driver, namespace, args.camera_startup_timeout, log_path)
        if getattr(args, "execute", False):
            verify_camera(node, namespace, args.serial)
        node.destroy_node()
        node = None
        context.try_shutdown()
        yield
    finally:
        try:
            camera_view._stop_process(driver)
        finally:
            if log is not None:
                log.close()
            if node is not None:
                node.destroy_node()
            context.try_shutdown()
