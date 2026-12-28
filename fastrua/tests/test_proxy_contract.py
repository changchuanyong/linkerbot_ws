"""The model-facing robot.* signatures must match the upstream RoboLab proxy.

Skipped when the upstream checkout is absent (the proxy imports upstream
result types). With third_party/Fast-RUA deployed, compares every public
method signature against real/franka/robolab_proxy.Robot directly.
"""
import importlib
import inspect

import pytest

METHODS = ("goto", "arc", "gripper", "home", "wait", "find", "measure", "to_world",
           "to_pixel", "state", "image", "depth", "look", "camera")
PROPERTIES = ("task", "things")


@pytest.fixture(scope="module")
def proxies():
    ours = pytest.importorskip("rua_harness.real.linkerbot_a7.proxy",
                               reason="upstream Fast-RUA checkout not deployed")
    try:
        upstream = importlib.import_module("rua_harness.real.franka.robolab_proxy")
    except ImportError as exc:
        pytest.skip(f"upstream robolab_proxy not importable: {exc}")
    return ours.Robot, upstream.Robot


@pytest.mark.parametrize("method", METHODS)
def test_method_signatures_match(proxies, method):
    ours, upstream = proxies
    assert str(inspect.signature(getattr(ours, method))) == \
        str(inspect.signature(getattr(upstream, method))), method


@pytest.mark.parametrize("prop", PROPERTIES)
def test_properties_exist(proxies, prop):
    ours, upstream = proxies
    assert isinstance(getattr(ours, prop), property)
    assert isinstance(getattr(upstream, prop), property)


def test_repr_lists_same_calls(proxies):
    ours, upstream = proxies
    assert repr(ours(lambda *a: None)) == repr(upstream(lambda *a: None))