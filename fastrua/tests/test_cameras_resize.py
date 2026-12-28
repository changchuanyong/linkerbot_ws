import numpy as np
import pytest

from rua_harness.real.linkerbot_a7.cameras import OrbbecCameras, resize_rgbd


def test_half_pixel_k_scaling():
    K = np.array([[600.0, 0.0, 423.5], [0.0, 600.0, 239.5], [0.0, 0.0, 1.0]])
    rgb = np.zeros((480, 848, 3), dtype=np.uint8)
    depth = np.ones((480, 848), dtype=np.float32)
    _, _, K2 = resize_rgbd(rgb, depth, K, (640, 360))
    sx, sy = 640 / 848, 360 / 480
    assert K2[0, 0] == pytest.approx(600 * sx)
    assert K2[1, 1] == pytest.approx(600 * sy)
    assert K2[0, 2] == pytest.approx((423.5 + 0.5) * sx - 0.5)
    assert K2[1, 2] == pytest.approx((239.5 + 0.5) * sy - 0.5)


def test_depth_nearest_and_nan():
    rgb = np.zeros((2, 2, 3), dtype=np.uint8)
    depth = np.array([[0.5, 0.0], [np.nan, 1.0]], dtype=np.float32)
    _, out, _ = resize_rgbd(rgb, depth, np.eye(3), (4, 4))
    assert out.shape == (4, 4)
    assert out[0, 0] == pytest.approx(0.5)
    assert np.isnan(out[0, 2])  # zero-depth hole stays invalid
    assert np.isnan(out[2, 0])  # NaN stays invalid
    assert out[2, 2] == pytest.approx(1.0)


def test_wrist_refused():
    config = {
        "cameras": [{
            "name": "over_shoulder", "transform_name": "T_base_camera",
            "K": np.eye(3).tolist(), "transform": np.eye(4).tolist(),
            "image_size": [848, 480],
        }],
    }
    cams = OrbbecCameras(config)
    assert cams.name("head") == "over_shoulder"
    assert cams.name("external") == "over_shoulder"
    with pytest.raises(ValueError, match="no wrist camera"):
        cams.name("wrist")
    with pytest.raises(ValueError, match="unknown camera"):
        cams.name("top")


def test_two_camera_config_refused():
    config = {"cameras": [
        {"name": "over_shoulder", "transform_name": "T_base_camera",
         "K": np.eye(3).tolist(), "transform": np.eye(4).tolist(), "image_size": [848, 480]},
        {"name": "wrist", "transform_name": "T_base_camera",
         "K": np.eye(3).tolist(), "transform": np.eye(4).tolist(), "image_size": [848, 480]},
    ]}
    with pytest.raises(ValueError, match="exactly one camera"):
        OrbbecCameras(config)