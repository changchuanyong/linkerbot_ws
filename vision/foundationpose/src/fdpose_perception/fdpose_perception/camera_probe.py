"""Read-only, bounded discovery of an existing Gemini ROS driver."""

import argparse
import json


def main():
    import rclpy
    from orbbec_camera_msgs.srv import GetDeviceInfo
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--namespace", default="/gemini")
    args = parser.parse_args()
    namespace = "/" + args.namespace.strip("/")
    context = Context()
    rclpy.init(context=context)
    node = rclpy.create_node("fdpose_camera_probe", context=context, enable_rosout=False)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(node)
    try:
        client = node.create_client(GetDeviceInfo, namespace + "/get_device_info")
        if not client.wait_for_service(timeout_sec=1.5):
            return 2
        future = client.call_async(GetDeviceInfo.Request())
        executor.spin_until_future_complete(future, timeout_sec=1.5)
        response = future.result() if future.done() else None
        if response is None or not response.success:
            return 2
        device = response.info
        if device.serial_number != args.serial:
            print(
                f"Camera serial mismatch: {device.serial_number}, expected {args.serial}",
                flush=True,
            )
            return 3
        print(
            json.dumps(
                {"camera": device.name, "serial": device.serial_number, "namespace": namespace},
                ensure_ascii=False,
            ),
            flush=True,
        )
        return 0
    finally:
        executor.shutdown()
        node.destroy_node()
        context.try_shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
