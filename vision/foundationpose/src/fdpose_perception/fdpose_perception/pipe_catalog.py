"""Eight pipe classes, their part profiles and GBK-safe SolidWorks PLY loading."""

from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path

UNIT_SCALE = {"m": 1.0, "mm": 0.001}


@dataclass(frozen=True)
class PipeTarget:
    class_id: int
    name: str
    part: str
    mesh: Path
    geometry: Path
    units: str


def load_catalog(classes_path, parts_dir, root):
    """Map the eight YOLO class names to their part profiles in class order."""
    names = Path(classes_path).read_text(encoding="utf-8-sig").splitlines()
    by_name = {}
    for path in sorted(Path(parts_dir).glob("*.json")):
        profile = json.loads(path.read_text(encoding="utf-8"))
        name = profile.get("class_name")
        weights = str(profile.get("weights", ""))
        if name and profile.get("detector", "yolo") == "yolo" and weights.endswith(".engine"):
            by_name.setdefault(name, []).append((path.stem, profile))
    targets = []
    for class_id, name in enumerate(names):
        candidates = by_name.get(name, [])
        if not candidates:
            raise ValueError(f"No part profile for class {class_id} = {name}")
        candidates.sort(key=lambda item: ("_cad" in item[0], item[0]))
        part, profile = candidates[0]
        if profile.get("class_id") != class_id:
            raise ValueError(
                f"Class order mismatch: {name} is class {profile.get('class_id')} "
                f"in {part}.json, expected {class_id}"
            )
        targets.append(
            PipeTarget(
                class_id,
                name,
                part,
                Path(root) / profile["mesh"],
                Path(root) / profile["geometry"],
                profile["mesh_units"],
            )
        )
    if len(targets) != 8:
        raise ValueError(f"Expected 8 pipe classes, got {len(targets)}")
    for target in targets:
        for path in (target.mesh, target.geometry):
            if not path.is_file():
                raise ValueError(f"Missing asset for {target.name}: {path}")
    return tuple(targets)


def load_mesh_file(path, units):
    """Load a SolidWorks PLY whose unit comment may be GBK-encoded."""
    import numpy as np
    import trimesh

    path = Path(path)
    if units not in UNIT_SCALE:
        raise ValueError(f"Unsupported mesh units: {units}")
    if path.suffix.lower() != ".ply":
        mesh = trimesh.load(path, force="mesh")
        mesh.apply_scale(UNIT_SCALE[units])
        return mesh
    header = []
    with path.open("rb") as source:
        for _ in range(256):
            line = source.readline(4096)
            if not line or not line.endswith(b"\n"):
                raise ValueError(f"Invalid PLY header: {path}")
            if line.startswith(b"comment ") and not line.isascii():
                continue  # SOLIDWORKS writes the unit as GBK; units come from config.
            header.append(line)
            if line.strip() == b"end_header":
                break
        else:
            raise ValueError(f"PLY header is too long: {path}")
        payload = source.read()
    mesh = trimesh.load(BytesIO(b"".join(header) + payload), file_type="ply", force="mesh")
    mesh.apply_scale(UNIT_SCALE[units])
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all() or not (mesh.extents > 0).all():
        raise ValueError(f"Invalid mesh geometry: {path}")
    return mesh


def load_pipe_mesh(target):
    return load_mesh_file(target.mesh, target.units)
