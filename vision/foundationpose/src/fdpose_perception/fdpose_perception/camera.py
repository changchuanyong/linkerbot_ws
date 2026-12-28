"""Live RGB-D camera contract and rectification maps for the Orbbec Gemini."""

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np


class RGBDTimeout(RuntimeError):
    """No fresh synchronized RGB-D frame; consumers may wait and reinitialize."""


@dataclass
class RGBDStream:
    """Live RGB-D camera contract.

    ``read_frame`` returns RGB8, aligned depth in meters, frame counter and
    timestamp in milliseconds.  ``latest_color`` is an optional side channel
    for display consumers.  It returns the newest RGB8 frame without consuming
    the synchronized RGB-D stream.
    """

    K: np.ndarray
    metadata: dict
    read_frame: Callable[[], tuple[np.ndarray, np.ndarray, int, float]]
    ros_stamp_ns: Callable[[], int] | None = None
    latest_color: Callable[[int, float], tuple[np.ndarray, int, float] | None] | None = None
    receive_age_samples: Callable[[], list] | None = None


def rectify_maps(K, coefficients, size):
    """Return cv2 remap maps, or None when the distortion is negligible.

    Distortion-model acceptance stays with the caller: each SDK reports models
    differently and rejecting an unsupported model is a device-boundary check.
    """
    import cv2

    coefficients = np.asarray(coefficients, dtype=float)
    if not np.any(np.abs(coefficients) > 0.0):
        return None
    matrix = np.asarray(K, dtype=float)
    return cv2.initUndistortRectifyMap(
        matrix, coefficients, None, matrix, (int(size[0]), int(size[1])), cv2.CV_32FC1
    )
