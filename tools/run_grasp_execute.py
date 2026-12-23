"""Legacy Spark capture wrapper. Running without arguments requests real motion."""

import argparse
from pathlib import Path

import runlog

CAPTURES = Path(__file__).resolve().parents[1] / "camera_captures"


def save_imshow(title, image):
    import cv2

    CAPTURES.mkdir(exist_ok=True)
    if "projected palm pose" in title:
        path = CAPTURES / "grasp_preview_palm.png"
    else:
        path = CAPTURES / "grasp_preview_detect.png"
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Cannot save preview: {path}")
    print(f"[preview] saved {path}", flush=True)


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    import grasp_camera

    grasp_camera.prepare_environment()
    import cv2
    import grasp_pipe as grasp

    args = grasp.parse_args(
        [
            "--execute",
            "--settle-timeout",
            "8",
        ]
    )
    print(
        "[exec] calibration:",
        args.calibration,
        "side:",
        args.side,
        "can:",
        args.can,
        "hand-can:",
        args.hand_can,
        "settle:",
        args.settle_timeout,
        flush=True,
    )

    # Cancel the preview after saving. CSV staging can already have moved the arm.
    def cancel_preview(delay):
        return ord("q") if delay == 1 else -1

    original = cv2.imshow, cv2.waitKey
    try:
        cv2.imshow, cv2.waitKey = save_imshow, cancel_preview
        return grasp.run(args)
    finally:
        cv2.imshow, cv2.waitKey = original


if __name__ == "__main__":
    with runlog.session("run_grasp_execute", route="dynamic"):
        raise SystemExit(main())
