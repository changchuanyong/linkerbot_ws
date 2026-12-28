"""Shared geometry for the printed A7 target and both acquisition paths."""
from __future__ import annotations

import math

import numpy as np

from . import DATA_DIR


SIZE = 5
SQUARE_MM = 25.0
MARKER_RATIO = 0.70
DICTIONARY = "DICT_4X4_50"
MIN_CORNERS = 8


def add_options(parser):
    parser.add_argument("--weighting", choices=("raw", "equal", "median"), default="raw",
                        help="ChArUco loss: raw corners, equal poses, or per-ID median")
    parser.add_argument("--target", choices=("charuco", "apriltag"))
    parser.add_argument("--square-mm", type=float,
                        help="Measured ChArUco square side, mm (default 25, marker ratio 0.7)")


def configure(parser, args, *, manual):
    if args.target is None:
        args.target = "charuco" if manual and args.tag_size is None else "apriltag"
    if args.target == "apriltag":
        if args.square_mm is not None:
            parser.error("--square-mm requires --target charuco")
        if manual and args.tag_id is None:
            args.tag_id = 0
        return
    if args.tag_size is not None or args.tag_id is not None:
        parser.error("ChArUco uses --square-mm, omit --tag-id and --tag-size")
    if args.square_mm is None:
        args.square_mm = SQUARE_MM
    if not math.isfinite(args.square_mm) or args.square_mm <= 0:
        parser.error("--square-mm must be finite and positive")
    # Preserve small marker cells in low-resolution head-camera images.
    args.no_rgb_denoise = True
    if args.output_dir is None:
        name = "manual_charuco" if manual else "auto_charuco"
        args.output_dir = DATA_DIR / name


def geometry(square_mm):
    return dict(type="charuco", squares_x=SIZE, squares_y=SIZE,
                dictionary=DICTIONARY, square_length_m=square_mm / 1000,
                marker_length_m=square_mm * MARKER_RATIO / 1000,
                min_corners=MIN_CORNERS, origin="top left outer corner, x right, y down")


def make_board(cv2, square_mm=SQUARE_MM):
    a = getattr(cv2, "aruco", None)
    if a is None or not hasattr(a, DICTIONARY):
        raise RuntimeError("ChArUco requires OpenCV with cv2.aruco")
    dictionary = a.getPredefinedDictionary(getattr(a, DICTIONARY))
    side = square_mm / 1000
    if hasattr(a, "CharucoBoard_create"):
        board = a.CharucoBoard_create(SIZE, SIZE, side, side * MARKER_RATIO, dictionary)
    elif hasattr(a, "CharucoBoard"):
        board = a.CharucoBoard((SIZE, SIZE), side, side * MARKER_RATIO, dictionary)
    else:
        raise RuntimeError("OpenCV lacks CharucoBoard bindings")
    return board, dictionary


def make_detector(cv2, square_mm):
    board, dictionary = make_board(cv2, square_mm)
    a = cv2.aruco
    if hasattr(a, "CharucoDetector"):
        detector = a.CharucoDetector(board)

        def detect(gray):
            return detector.detectBoard(gray)[:2]
    elif hasattr(a, "interpolateCornersCharuco"):
        def detect(gray):
            # Use legacy defaults on the Spark OpenCV 4.6 build.
            markers, ids, _ = a.detectMarkers(gray, dictionary)
            if ids is None or len(ids) < 2:
                return None, None
            return a.interpolateCornersCharuco(markers, ids, gray, board)[1:3]
    else:
        raise RuntimeError("OpenCV lacks ChArUco corner interpolation")

    def detect_with_retry(gray):
        corners, ids = detect(gray)
        if correspondences(corners, ids, square_mm) is not None:
            return corners, ids
        large = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        retry, retry_ids = detect(large)
        if retry is None or retry_ids is None:
            return corners, ids
        # Undo resize around pixel centers. PnP always uses the original K, D.
        return (retry + 0.5) / 2 - 0.5, retry_ids

    return detect_with_retry


def correspondences(corners, ids, square_mm):
    """Index the inner chessboard grid by corner ID, including partial views."""
    if corners is None or ids is None:
        return None
    ids = np.asarray(ids).ravel()
    pixels = np.ascontiguousarray(corners, dtype=np.float64).reshape(-1, 2)
    n = SIZE - 1
    if (len(ids) < MIN_CORNERS or len(pixels) != len(ids)
            or len(np.unique(ids)) != len(ids) or ids.min() < 0 or ids.max() >= n*n
            or not np.isfinite(pixels).all()):
        return None
    xy = np.column_stack((ids % n, ids // n)) + 1
    if np.any(np.ptp(xy, axis=0) < 2):
        return None
    points = np.zeros((len(ids), 3), dtype=np.float64)
    points[:, :2] = xy * (square_mm / 1000)
    return points, pixels
