"""Select this checkout's hardware SDK sources before loading native dependencies."""

from importlib.util import find_spec
from pathlib import Path
import sys


VENDOR = Path(__file__).resolve().parents[1] / "third_party"
SOURCES = {
    "arm": "linkerbot-arm-python",
    "hand": "linkerbot-hand-python",
    "transport": "linkerbot-transport",
}


def use_sdk(device):
    """Refuse missing or already-loaded foreign SDKs instead of mixing versions."""
    packages = {f"linkerbot_{name}": VENDOR / SOURCES[name] / "src" for name in (device, "transport")}
    for package, source in packages.items():
        expected = source / package / "__init__.py"
        if not expected.is_file():
            raise ImportError(f"Missing {expected}. Run python tools/fetch_vendor_deps.py --with-hand")
        if expected.resolve() != expected:
            raise ImportError(f"Expected local SDK source, found redirected path: {expected}")

    previous = sys.path[:]
    try:
        paths = [str(source) for source in packages.values()]
        sys.path[:] = paths + [path for path in previous if path not in paths]
        for package, source in packages.items():
            spec = find_spec(package)
            if (
                not spec
                or not spec.origin
                or Path(spec.origin).resolve() != source / package / "__init__.py"
            ):
                raise ImportError(f"{package} must be loaded from {source}, got {spec}")
    except Exception:
        sys.path[:] = previous
        raise
