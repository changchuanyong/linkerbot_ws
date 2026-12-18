#!/usr/bin/env python3
"""Verify aligned ROS RGB-D using the same camera adapter as live_pose."""

import argparse
import json

import numpy as np

from fdpose_perception.orbbec_ros import open_orbbec_ros


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("serial")
    parser.add_argument("--camera-namespace", default="/gemini")
    args = parser.parse_args()
    with open_orbbec_ros(args.serial, args.camera_namespace) as camera:
        shape = tuple(reversed(camera.metadata["rgb_resolution"]))
        counts, stamps = [], []
        for _ in range(10):
            rgb, depth, _, stamp_ms = camera.read_frame()
            if rgb.shape != (*shape, 3) or depth.shape != shape:
                raise RuntimeError("Unexpected aligned RGB-D image shape")
            counts.append(int(np.count_nonzero(np.isfinite(depth) & (depth > 0))))
            stamps.append(stamp_ms)
        if not any(counts) or not np.all(np.diff(stamps) > 0):
            raise RuntimeError("No valid depth or non-increasing image timestamps")
        print(
            json.dumps(
                {
                    **camera.metadata,
                    "pairs": len(counts),
                    "fps_from_color_stamps": 9000 / (stamps[-1] - stamps[0]),
                    "valid_depth_pixels_last_frame": counts[-1],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
