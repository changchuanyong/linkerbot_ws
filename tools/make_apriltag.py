#!/usr/bin/env python3
"""Generate a printable AprilTag 36h11 PNG for eye-to-hand calibration."""

import runlog
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", type=int, default=0, help="AprilTag ID (default: 0)")
    parser.add_argument("--pixels", type=int, default=800, help="PNG width/height in pixels")
    parser.add_argument("--output", type=Path, default=Path("apriltag_36h11_id0.png"))
    args = parser.parse_args()
    if args.id < 0 or args.pixels < 100:
        parser.error("--id must be >= 0 and --pixels must be >= 100")
    try:
        import cv2
    except ImportError as exc:
        raise SystemExit("OpenCV is required; install opencv-contrib-python in the active venv") from exc
    if not hasattr(cv2, "aruco"):
        raise SystemExit("cv2.aruco missing; install opencv-contrib-python")
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    marker = cv2.aruco.generateImageMarker(dictionary, args.id, args.pixels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), marker):
        raise SystemExit(f"Could not write {args.output}")
    print(f"Saved {args.output.resolve()}")
    print("Print without fit-to-page scaling. Measure the black square edge after printing;")
    print("pass that measured edge length in meters using --tag-size (e.g. 40 mm -> 0.04).")
    print(f"Use --tag-id {args.id} during calibration.")


if __name__ == "__main__":
    with runlog.session('make_apriltag'):
        main()
