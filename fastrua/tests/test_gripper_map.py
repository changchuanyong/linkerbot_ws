import pytest

from rua_harness.real.linkerbot_a7 import gripper_map as gm

CONFIG = {
    "gripper": {
        "open_percent": [100] * 6,
        "close_percent": [40, 7, 0, 0, 0, 0],
        "generic_close_percent": [30, 10, 10, 10, 10, 10],
        "nominal_stroke_m": 0.10,
    }
}


def test_open_close_vectors():
    assert gm.percent_for_opening(1, CONFIG) == [100.0] * 6
    assert gm.percent_for_opening(0, CONFIG) == [40.0, 7.0, 0.0, 0.0, 0.0, 0.0]
    assert gm.percent_for_opening(0, CONFIG, preset="generic") == [30.0] + [10.0] * 5


@pytest.mark.parametrize("bad", [0.5, -1, 2, 0.01])
def test_partial_opening_refused(bad):
    with pytest.raises(ValueError):
        gm.percent_for_opening(bad, CONFIG)


def test_opening_width_roundtrip():
    percent = gm.percent_for_opening(0, CONFIG)
    opening = gm.opening_from_percent(percent)
    assert opening == pytest.approx(sum(percent) / 600.0)
    width = gm.width_from_opening(opening, 0.10)
    assert 0.0 <= width <= 0.10


def test_empty_hand_full_close_not_drop():
    # mean of [40,7,0,0,0,0] = 7.83% -> width 7.8mm > HOLD_MIN_M
    opening = gm.opening_from_percent([40, 7, 0, 0, 0, 0])
    assert gm.width_from_opening(opening, 0.10) > gm.HOLD_MIN_M


def test_holding_heuristic():
    assert gm.holding_from_close(False) is True   # stalled short => object between fingers
    assert gm.holding_from_close(True) is False   # reached full flexion => empty hand


def test_bad_preset_refused():
    bad = {"gripper": {"close_percent": [120, 0, 0, 0, 0, 0]}}
    with pytest.raises(ValueError):
        gm.percent_for_opening(0, bad)