"""Bounded, JSON-safe values for log records."""

from __future__ import annotations

import math
from pathlib import Path

_SENSITIVE = ("password", "passwd", "token", "secret", "api_key", "apikey", "authorization")
_MAX_DEPTH = 4
_MAX_ITEMS = 256
_MAX_TEXT = 2048


def clean(value, *, depth=0):
    if depth > _MAX_DEPTH:
        return "<depth>"
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return value[:_MAX_TEXT]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        result = {}
        for index, (key, item) in enumerate(value.items()):
            if index >= _MAX_ITEMS:
                result["<truncated>"] = True
                break
            name = str(key)
            if any(word in name.lower() for word in _SENSITIVE):
                result[name] = "<redacted>"
            else:
                result[name] = clean(item, depth=depth + 1)
        return result
    if isinstance(value, (list, tuple)):
        items = [clean(item, depth=depth + 1) for item in value[:_MAX_ITEMS]]
        if len(value) > _MAX_ITEMS:
            items.append("<truncated>")
        return items
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)[:_MAX_TEXT]
    return number if math.isfinite(number) else None
