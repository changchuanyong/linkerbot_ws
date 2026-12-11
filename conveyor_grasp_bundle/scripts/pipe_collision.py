"""Shared segmented hollow-pipe collision geometry for MuJoCo demos."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path


def write_hollow_pipe_obj(
    path: Path,
    *,
    outer_radius: float,
    inner_radius: float,
    half_length: float,
    segments: int = 32,
) -> None:
    """Write a centered, open-ended visual tube mesh with local Z axis."""
    vertices = []
    for radius, z in (
        (outer_radius, -half_length),
        (outer_radius, half_length),
        (inner_radius, -half_length),
        (inner_radius, half_length),
    ):
        for index in range(segments):
            angle = 2.0 * math.pi * index / segments
            vertices.append((radius * math.cos(angle), radius * math.sin(angle), z))

    outer_bottom = 1
    outer_top = segments + 1
    inner_bottom = 2 * segments + 1
    inner_top = 3 * segments + 1
    faces = []
    for index in range(segments):
        next_index = (index + 1) % segments
        ob_i, ob_j = outer_bottom + index, outer_bottom + next_index
        ot_i, ot_j = outer_top + index, outer_top + next_index
        ib_i, ib_j = inner_bottom + index, inner_bottom + next_index
        it_i, it_j = inner_top + index, inner_top + next_index
        faces.extend((
            (ob_i, ob_j, ot_j, ot_i),
            (ib_i, it_i, it_j, ib_j),
            (ot_i, ot_j, it_j, it_i),
            (ob_i, ib_i, ib_j, ob_j),
        ))

    with Path(path).open("w", encoding="ascii") as obj_file:
        for x, y, z in vertices:
            obj_file.write(f"v {x:.8f} {y:.8f} {z:.8f}\n")
        for face in faces:
            obj_file.write("f " + " ".join(map(str, face)) + "\n")


def add_hollow_pipe_collision_geoms(
    body: ET.Element,
    *,
    radius: float,
    half_length: float,
    wall_thickness: float,
    mass: float,
    name_prefix: str,
    wall_rgba: str = "0.92 0.19 0.12 1",
    rim_rgba: str = "0.82 0.13 0.08 1",
    segments: int = 128,
) -> tuple[int, int]:
    """Attach a hollow side wall and both annular rims to one rigid body.

    Side-wall and rim boxes use the same tessellation, orientation, contact
    filters, and solver settings in the conveyor demo and free-hand scan.
    The side-wall boxes carry the requested mass; rim boxes add no mass.
    """
    if radius <= 0.0 or half_length <= 0.0 or wall_thickness <= 0.0:
        raise ValueError("pipe radius, half-length, and wall thickness must be positive")
    if 2.0 * wall_thickness >= 2.0 * radius:
        raise ValueError("pipe wall thickness must be smaller than its radius")
    if mass < 0.0 or segments < 8:
        raise ValueError("pipe mass must be non-negative and segments must be at least 8")

    center_radius = radius - wall_thickness * 0.5
    tangent_half_width = radius * math.sin(math.pi / segments) * 1.02
    contact = {
        "friction": "1.6 0.02 0.001",
        "solref": "0.004 1",
        "solimp": "0.95 0.99 0.001",
        "priority": "1",
        "condim": "4",
        "contype": "1",
        "conaffinity": "1",
        "group": "3",
    }

    for index in range(segments):
        theta = 2.0 * math.pi * index / segments
        half_theta = theta * 0.5
        attrs = {
            "name": f"{name_prefix}_wall_{index:02d}",
            "type": "box",
            "pos": (
                f"{center_radius * math.cos(theta):.6f} "
                f"{center_radius * math.sin(theta):.6f} 0"
            ),
            "quat": f"{math.cos(half_theta):.8f} 0 0 {math.sin(half_theta):.8f}",
            "size": (
                f"{wall_thickness * 0.5:.6f} "
                f"{tangent_half_width:.6f} {half_length:.6f}"
            ),
            "mass": f"{mass / segments:.8f}",
            "rgba": wall_rgba,
            **contact,
        }
        ET.SubElement(body, "geom", attrs)

    rim_half_thickness = wall_thickness * 0.5
    for end_index, z in enumerate((-half_length, half_length)):
        for index in range(segments):
            theta = 2.0 * math.pi * (index + 0.5) / segments
            half_theta = theta * 0.5
            attrs = {
                "name": f"{name_prefix}_rim_{end_index}_{index:02d}",
                "type": "box",
                "pos": (
                    f"{center_radius * math.cos(theta):.6f} "
                    f"{center_radius * math.sin(theta):.6f} {z:.6f}"
                ),
                "quat": f"{math.cos(half_theta):.8f} 0 0 {math.sin(half_theta):.8f}",
                "size": (
                    f"{wall_thickness * 0.5:.6f} "
                    f"{tangent_half_width:.6f} {rim_half_thickness:.6f}"
                ),
                "mass": "0",
                "rgba": rim_rgba,
                **contact,
            }
            ET.SubElement(body, "geom", attrs)

    return segments, 2 * segments
