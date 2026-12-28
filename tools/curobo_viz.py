#!/usr/bin/env python3
"""Optional Viser viewer for a curobo_ab JSON report.

The viewer reads raw trajectories from the report and shows both backends, the
fixed-station meshes, the three DN110 phases, frame-by-frame playback and red
markers for collision samples.  Viser is an optional dependency; a missing
installation only prints a notice and leaves the A/B tool unaffected.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
import time
import xml.etree.ElementTree as ET

import numpy as np

try:
    from curobo_offline.model import (
        FIXED_STATION_PIPE_HEIGHT_M,
        FIXED_STATION_PIPE_POSE_XYZ_M,
        FIXED_STATION_PIPE_RADIUS_M,
        FIXED_STATION_TABLE_DIMS_M,
        FIXED_STATION_TABLE_POSE_XYZ_M,
        O6_ENVELOPE_CENTER_M,
        O6_ENVELOPE_SIZE_M,
        default_assets,
    )
except ModuleNotFoundError:
    from tools.curobo_offline.model import (
        FIXED_STATION_PIPE_HEIGHT_M,
        FIXED_STATION_PIPE_POSE_XYZ_M,
        FIXED_STATION_PIPE_RADIUS_M,
        FIXED_STATION_TABLE_DIMS_M,
        FIXED_STATION_TABLE_POSE_XYZ_M,
        O6_ENVELOPE_CENTER_M,
        O6_ENVELOPE_SIZE_M,
        default_assets,
    )


STAGE_COLORS = {
    "pregrasp": (0.20, 0.45, 1.00),
    "contact": (1.00, 0.55, 0.10),
    "lift": (0.20, 0.80, 0.35),
}
BACKEND_BRIGHTNESS = {"sdk": 1.0, "curobo": 0.55}
COLLISION_COLOR = (255, 20, 20)
HAND_MOUNT_XYZ_M = (-0.0225, 0.0, -0.0705)
HAND_MOUNT_RPY = (3.1416, 0.0, 1.5708)
# SDK link -> (STL file in the right-arm mesh dir, mirror y to match the SDK frame)
A7_LINK_MESHES = (
    ("Right_Shoulder_Pitch_Link", "R1_Link.STL", False),
    ("Right_Shoulder_Roll_Link", "R2_Link.STL", False),
    ("Right_Shoulder_Yaw_Link", "R3_Link.STL", False),
    ("Right_Elbow_Pitch_Link", "R4_Link.STL", True),
    ("Right_Wrist_Yaw_Link", "R5_Link.STL", False),
    ("Right_Wrist_Pitch_Link", "R6_Link.STL", False),
    ("Right_Wrist_Roll_Link", "R7_Link.STL", False),
)


def import_viser():
    try:
        import viser
    except Exception as exc:
        raise SystemExit(f"Viser is optional and unavailable: {exc}")
    return viser


def stage_group(stage: str) -> str:
    """Map a stage label to pregrasp, contact or lift."""
    if stage in ("contact", "descend"):
        return "contact"
    if stage == "lift":
        return "lift"
    return "pregrasp"


def segment_colors(stages, backend: str) -> np.ndarray:
    """Per-segment start/end RGB colors by stage, dimmed for the CuRobo backend."""
    brightness = BACKEND_BRIGHTNESS.get(backend, 1.0)
    colors = np.asarray(
        [[value * brightness for value in STAGE_COLORS[stage_group(stage)]] for stage in list(stages)[1:]],
        dtype=float,
    )
    return np.repeat(colors[:, None, :], 2, axis=1)


def line_points(xyz) -> np.ndarray:
    points = np.asarray(xyz, dtype=float).reshape(-1, 3)
    if len(points) < 2:
        return np.zeros((0, 2, 3), dtype=float)
    return np.stack([points[:-1], points[1:]], axis=1)


def frame_table(report_scenario: dict, backend: str) -> list[dict]:
    """Per-frame playback table from one backend's raw report trajectory."""
    row = report_scenario.get(backend) or {}
    trajectory = row.get("trajectory") or {}
    q = trajectory.get("q") or []
    if not q:
        return []
    stages = list(trajectory.get("stages") or ["unknown"] * len(q))
    time_s = trajectory.get("time_s")
    tcp_xyz = trajectory.get("tcp_xyz") or []
    tcp_poses = trajectory.get("tcp_poses")
    clearances = row.get("frame_clearance_m") or [None] * len(q)
    by_frame: dict[int, list[dict]] = {}
    for sample in row.get("collision_samples") or []:
        raw_index = sample.get("raw_sample")
        if raw_index is not None:
            by_frame.setdefault(int(raw_index), []).append(sample)
    frames = []
    for index in range(len(q)):
        samples = by_frame.get(index, [])
        frames.append({
            "index": index,
            "q": [float(value) for value in q[index]],
            "time_s": None if time_s is None else float(time_s[index]),
            "stage": stages[index],
            "tcp_xyz": [float(value) for value in tcp_xyz[index]] if index < len(tcp_xyz) else None,
            "tcp_pose": [float(value) for value in tcp_poses[index]] if tcp_poses is not None and index < len(tcp_poses) else None,
            "clearance_m": None if index >= len(clearances) else clearances[index],
            "colliding": bool(samples),
            "pairs": sorted({str(sample.get("pair")) for sample in samples if sample.get("pair")}),
        })
    return frames


def frame_text(frame: dict) -> str:
    time_text = "n/a" if frame["time_s"] is None else f"{frame['time_s']:.3f} s"
    clearance_text = "n/a" if frame["clearance_m"] is None else f"{frame['clearance_m'] * 1000.0:.1f} mm"
    pair_text = ", ".join(frame["pairs"]) if frame["pairs"] else "none"
    return f"frame {frame['index']}: t={time_text} stage={frame['stage']} min_clearance={clearance_text} collision_pairs={pair_text}"


def contact_tcp_pose(scenario: dict):
    for segment in scenario.get("segments") or []:
        if segment.get("name") in ("contact", "descend"):
            return segment.get("target_pose_zyx")
    return None


def _rotation(rpy) -> np.ndarray:
    roll, pitch, yaw = (float(value) for value in rpy)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.asarray([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ], dtype=float)


def _axis_angle(axis, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    norm = float(np.linalg.norm(axis))
    if norm == 0.0:
        return np.eye(3)
    x, y, z = axis / norm
    skew = np.asarray([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)


def _matrix_to_wxyz(rotation: np.ndarray) -> tuple[float, float, float, float]:
    trace = float(rotation[0, 0] + rotation[1, 1] + rotation[2, 2])
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        return (
            0.25 * scale,
            (rotation[2, 1] - rotation[1, 2]) / scale,
            (rotation[0, 2] - rotation[2, 0]) / scale,
            (rotation[1, 0] - rotation[0, 1]) / scale,
        )
    if rotation[0, 0] > rotation[1, 1] and rotation[0, 0] > rotation[2, 2]:
        scale = math.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
        return (
            (rotation[2, 1] - rotation[1, 2]) / scale,
            0.25 * scale,
            (rotation[0, 1] + rotation[1, 0]) / scale,
            (rotation[0, 2] + rotation[2, 0]) / scale,
        )
    if rotation[1, 1] > rotation[2, 2]:
        scale = math.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
        return (
            (rotation[0, 2] - rotation[2, 0]) / scale,
            (rotation[0, 1] + rotation[1, 0]) / scale,
            0.25 * scale,
            (rotation[1, 2] + rotation[2, 1]) / scale,
        )
    scale = math.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
    return (
        (rotation[1, 0] - rotation[0, 1]) / scale,
        (rotation[0, 2] + rotation[2, 0]) / scale,
        (rotation[1, 2] + rotation[2, 1]) / scale,
        0.25 * scale,
    )


def parse_urdf_joints(path: Path) -> list[dict]:
    root = ET.parse(path).getroot()
    joints = []
    for joint in root.findall("joint"):
        origin = joint.find("origin")
        axis = joint.find("axis")
        joints.append({
            "type": joint.get("type"),
            "xyz": [float(value) for value in (origin.get("xyz") if origin is not None else "0 0 0").split()],
            "rpy": [float(value) for value in (origin.get("rpy") if origin is not None else "0 0 0").split()],
            "axis": [float(value) for value in (axis.get("xyz") if axis is not None else "0 0 0").split()],
            "parent": joint.find("parent").get("link"),
            "child": joint.find("child").get("link"),
        })
    return joints


def arm_link_poses(urdf_path: Path, q, tcp_offset_m=(0.0, 0.0, 0.0)) -> dict[str, tuple[list[float], tuple[float, float, float, float]]]:
    """Pose of each SDK A7 link, the O6 envelope link and the TCP for q."""
    joints = parse_urdf_joints(urdf_path)
    joints.append({
        "type": "fixed", "xyz": list(HAND_MOUNT_XYZ_M), "rpy": list(HAND_MOUNT_RPY),
        "axis": [0.0, 0.0, 0.0], "parent": "Right_Wrist_Roll_Link", "child": "O6_Envelope_Link",
    })
    joints.append({
        "type": "fixed", "xyz": [float(value) for value in tcp_offset_m], "rpy": [0.0, 0.0, 0.0],
        "axis": [0.0, 0.0, 0.0], "parent": "Right_Wrist_Roll_Link", "child": "A7_TCP",
    })
    frames = {"Base_Link": (np.eye(3), np.zeros(3))}
    index = 0
    for joint in joints:
        if joint["parent"] not in frames:
            continue
        parent_rotation, parent_translation = frames[joint["parent"]]
        translation = parent_translation + parent_rotation @ np.asarray(joint["xyz"], dtype=float)
        rotation = parent_rotation @ _rotation(joint["rpy"])
        if joint["type"] == "revolute":
            rotation = rotation @ _axis_angle(joint["axis"], float(q[index]))
            index += 1
        frames[joint["child"]] = (rotation, translation)
    return {
        name: ([float(value) for value in translation], _matrix_to_wxyz(rotation))
        for name, (rotation, translation) in frames.items()
    }


def _pose_matrix(pose) -> tuple[np.ndarray, np.ndarray]:
    x, y, z, rx, ry, rz = (float(value) for value in pose)
    return _rotation((rx, ry, rz)), np.asarray([x, y, z], dtype=float)


def attached_pipe_pose(tcp_pose, contact_tcp_pose):
    """Pipe pose when the pipe moves rigidly with the TCP from the contact pose."""
    rotation_tcp, translation_tcp = _pose_matrix(tcp_pose)
    rotation_contact, translation_contact = _pose_matrix(contact_tcp_pose)
    rotation_pipe = rotation_tcp @ rotation_contact.T
    translation_pipe = translation_tcp + rotation_tcp @ (
        rotation_contact.T @ (np.asarray(FIXED_STATION_PIPE_POSE_XYZ_M, dtype=float) - translation_contact)
    )
    return [*(float(value) for value in translation_pipe), *_matrix_to_wxyz(rotation_pipe)]


def box_mesh(center, size) -> tuple[np.ndarray, np.ndarray]:
    center = np.asarray(center, dtype=float)
    half = np.asarray(size, dtype=float) / 2.0
    signs = np.asarray([
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
    ], dtype=float)
    vertices = center + signs * half
    faces = np.asarray([
        [0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [1, 2, 6], [1, 6, 5], [0, 3, 7], [0, 7, 4],
    ], dtype=int)
    return vertices, faces


def cylinder_mesh(center, radius: float, height: float, segments: int = 32) -> tuple[np.ndarray, np.ndarray]:
    center = np.asarray(center, dtype=float)
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    ring = np.stack([np.cos(angles) * radius, np.sin(angles) * radius], axis=1)
    bottom = np.column_stack([ring, np.full(segments, -height / 2.0)]) + center
    top = np.column_stack([ring, np.full(segments, height / 2.0)]) + center
    vertices = np.vstack([
        bottom, top,
        center + np.asarray([0.0, 0.0, -height / 2.0]),
        center + np.asarray([0.0, 0.0, height / 2.0]),
    ])
    faces = []
    for index in range(segments):
        nxt = (index + 1) % segments
        faces.append([index, nxt, segments + nxt])
        faces.append([index, segments + nxt, segments + index])
        faces.append([2 * segments, nxt, index])
        faces.append([2 * segments + 1, segments + index, segments + nxt])
    return vertices, np.asarray(faces, dtype=int)


def load_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = Path(path).read_bytes()
    if data.startswith(b"version https://git-lfs"):
        raise ValueError(f"STL mesh is a git-lfs pointer, not checked out: {path}")
    if data[:5].lower() == b"solid" and b"facet" in data[:1000].lower():
        vertices = []
        for line in data.decode("utf-8", "ignore").splitlines():
            parts = line.split()
            if parts and parts[0] == "vertex":
                vertices.append([float(value) for value in parts[1:4]])
        vertices = np.asarray(vertices, dtype=float)
    else:
        count = struct.unpack("<I", data[80:84])[0]
        record = np.frombuffer(
            data, dtype=np.dtype([("normal", "<3f4"), ("vertices", "<9f4"), ("attribute", "<u2")]),
            count=count, offset=84,
        )
        vertices = record["vertices"].reshape(-1, 3).astype(float)
    faces = np.arange(len(vertices), dtype=int).reshape(-1, 3)
    return vertices, faces


def _add_scene(server, assets) -> dict:
    handles = {}
    table_vertices, table_faces = box_mesh(FIXED_STATION_TABLE_POSE_XYZ_M, FIXED_STATION_TABLE_DIMS_M)
    server.scene.add_mesh_simple("/scene/fixed_table", table_vertices, table_faces, color=(150, 100, 60))
    pipe_vertices, pipe_faces = cylinder_mesh(
        FIXED_STATION_PIPE_POSE_XYZ_M, FIXED_STATION_PIPE_RADIUS_M, FIXED_STATION_PIPE_HEIGHT_M
    )
    handles["dn110_pipe"] = server.scene.add_mesh_simple(
        "/scene/dn110_pipe", pipe_vertices, pipe_faces, color=(200, 205, 210)
    )
    o6_vertices, o6_faces = box_mesh(O6_ENVELOPE_CENTER_M, O6_ENVELOPE_SIZE_M)
    handles["O6_Envelope_Link"] = server.scene.add_mesh_simple(
        "/scene/o6_envelope", o6_vertices, o6_faces, color=(90, 160, 200), opacity=0.6
    )
    for link, filename, mirror in A7_LINK_MESHES:
        path = assets.arm_collision_urdf.parent / "meshes" / filename
        if not path.exists():
            continue
        try:
            vertices, faces = load_stl(path)
        except (OSError, ValueError):
            continue
        if mirror:
            vertices = vertices * np.asarray([1.0, -1.0, 1.0])
        handles[link] = server.scene.add_mesh_simple(
            f"/scene/a7/{link}", vertices, faces, color=(120, 140, 160)
        )
    return handles


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--scenario", default=None, help="scenario_id (default first scenario)")
    parser.add_argument("--backend", choices=("sdk", "curobo"), default="sdk")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--repo-root", type=Path)
    args = parser.parse_args(argv)
    viser = import_viser()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    scenarios = report.get("scenarios") or []
    if not scenarios:
        raise SystemExit("report contains no scenarios")
    if args.scenario:
        matches = [item for item in scenarios if item.get("scenario_id") == args.scenario]
        if not matches:
            raise SystemExit(f"scenario not found in report: {args.scenario}")
        scenario = matches[0]
    else:
        scenario = scenarios[0]
    assets = default_assets(Path(args.repo_root).resolve() if args.repo_root else None)
    server = viser.ViserServer(host=args.host, port=args.port)
    scene_handles = _add_scene(server, assets)
    for backend in ("sdk", "curobo"):
        row = scenario.get(backend) or {}
        trajectory = row.get("trajectory") or {}
        tcp_xyz = trajectory.get("tcp_xyz") or []
        stages = trajectory.get("stages") or []
        if len(tcp_xyz) >= 2:
            points = line_points(tcp_xyz)
            colors = segment_colors(stages, backend)
            if len(colors) == len(points):
                server.scene.add_line_segments(f"/trajectories/{backend}", points, colors, thickness=0.006)
        for index, sample in enumerate(row.get("collision_samples") or []):
            xyz = sample.get("tcp_xyz")
            if xyz is None:
                continue
            server.scene.add_icosphere(
                f"/collisions/{backend}/{index}", radius=0.012, color=COLLISION_COLOR,
                position=tuple(float(value) for value in xyz),
            )
    frames = frame_table(scenario, args.backend)
    if not frames:
        print(f"no trajectory frames for backend {args.backend}")
        return 0
    tcp_offset_m = tuple(float(value) for value in scenario.get("tcp_offset_m") or (0.0, 0.0, 0.0))
    pipe_world_position = tuple(float(value) for value in FIXED_STATION_PIPE_POSE_XYZ_M)
    pipe_world_wxyz = (1.0, 0.0, 0.0, 0.0)
    contact_pose = contact_tcp_pose(scenario)
    with server.gui.add_folder("playback"):
        frame_slider = server.gui.add_slider("frame", 0, len(frames) - 1, 1, 0)
        play_button = server.gui.add_button("play/pause")
        speed_slider = server.gui.add_slider("speed (fps)", 1, 60, 1, 10)
        info_text = server.gui.add_text("frame info", frame_text(frames[0]), multiline=True)
    state = {"playing": False, "last": time.monotonic(), "index": 0.0}

    def show_frame(index: int) -> None:
        frame = frames[index]
        info_text.value = frame_text(frame)
        poses = arm_link_poses(assets.arm_urdf, frame["q"], tcp_offset_m)
        for name, handle in scene_handles.items():
            if name in poses and name != "dn110_pipe":
                position, wxyz = poses[name]
                handle.position = position
                handle.wxyz = wxyz
        pipe_handle = scene_handles.get("dn110_pipe")
        if pipe_handle is None:
            return
        if stage_group(frame["stage"]) == "lift":
            if contact_pose is not None and frame["tcp_pose"] is not None:
                pipe_pose = attached_pipe_pose(frame["tcp_pose"], contact_pose)
                pipe_handle.position = pipe_pose[:3]
                pipe_handle.wxyz = pipe_pose[3:]
                pipe_handle.visible = True
            else:
                pipe_handle.visible = False
        else:
            pipe_handle.position = pipe_world_position
            pipe_handle.wxyz = pipe_world_wxyz
            pipe_handle.visible = True

    @play_button.on_click
    def _toggle(_):
        state["playing"] = not state["playing"]
        state["last"] = time.monotonic()

    @frame_slider.on_update
    def _slider(_):
        state["index"] = float(frame_slider.value)
        state["playing"] = False
        show_frame(int(frame_slider.value))

    show_frame(0)
    print(f"Viser server running at http://{args.host}:{args.port}")
    try:
        while True:
            if state["playing"]:
                now = time.monotonic()
                elapsed = now - state["last"]
                state["last"] = now
                state["index"] = (state["index"] + elapsed * float(speed_slider.value)) % len(frames)
                index = int(state["index"])
                if frame_slider.value != index:
                    frame_slider.value = index
                show_frame(index)
            else:
                state["last"] = time.monotonic()
            time.sleep(0.02)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
