"""Resolve a part profile from config/parts/<name>.json into absolute asset paths."""

import hashlib
import json
from pathlib import Path


REQUIRED_KEYS = ("mesh", "geometry", "mesh_units")
PATH_KEYS = ("weights", "mesh", "geometry")


def part_config_path(root, name):
    return Path(root) / "config" / "parts" / f"{name}.json"


def sha256_file(path):
    """Hash a model file in chunks so a 10 MB engine does not need one big read."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_engine(path, *, expected_sha256=None, require_manifest=False):
    """Verify a target-built engine against its adjacent build record."""
    path = Path(path)
    manifest = path.with_suffix(".json")
    if manifest.is_file():
        metadata = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict):
            raise ValueError(f"Invalid TensorRT build record: {manifest}")
        expected_sha256 = metadata.get("engine_sha256")
        if (
            not isinstance(expected_sha256, str)
            or len(expected_sha256) != 64
            or any(char not in "0123456789abcdef" for char in expected_sha256)
        ):
            raise ValueError(f"Invalid engine_sha256 in {manifest}")
    elif require_manifest:
        raise FileNotFoundError(f"TensorRT build record missing: {manifest}. Rebuild the engine.")
    if expected_sha256 is not None:
        actual = sha256_file(path)
        if actual != expected_sha256:
            raise ValueError(
                f"TensorRT engine checksum mismatch: {path}. "
                f"Expected {expected_sha256}, got {actual}."
            )


def load_part(root, name):
    """Return the profile for one part with relative asset paths resolved against root.

    Unknown keys are preserved so profiles can carry engine checksums and notes.
    """
    path = part_config_path(root, name)
    if not path.is_file():
        raise FileNotFoundError(f"Part profile not found: {path}")
    profile = json.loads(path.read_text(encoding="utf-8"))
    missing = [key for key in REQUIRED_KEYS if not profile.get(key)]
    if missing:
        raise ValueError(f"Part profile {path} is missing: {', '.join(missing)}")
    for key in PATH_KEYS:
        value = profile.get(key)
        if value:
            profile[key] = str((Path(root) / value).resolve())
    profile["name"] = name
    profile["path"] = str(path)
    return profile
