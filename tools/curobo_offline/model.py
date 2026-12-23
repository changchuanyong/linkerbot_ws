"""Asset discovery and lightweight model preparation for offline planning.

The planner uses the SDK-compatible A7 arm URDF as its seven-DOF kinematic
source.  A conservative fixed O6 collision envelope and an explicit TCP link are
appended to a temporary URDF so the CuRobo model remains seven DOF while still
carrying the hand geometry through the path.

Collision geometry is expressed as explicit spheres attached to the SDK A7 link
frames.  Arm spheres are a four-sphere k-means cover of the arm STL meshes with
a 3 mm margin; every mesh vertex lies inside at least one sphere.  The right
elbow mesh is mirrored in y because the SDK right-arm elbow frame is the y-mirror
of the sim asset frame.  O6 uses a fixed 2x2x2 sphere cover of the conservative
hand box covering the open and closed hand states.  Links within two joints of each
other, plus the TCP against the wrist and hand links, are ignored for
self-collision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class AssetPaths:
    repo_root: Path
    arm_urdf: Path
    arm_collision_urdf: Path
    hand_urdf: Path
    workstation_urdf: Path
    pipe_collision_dir: Path
    side: str = "right"


@dataclass
class PreparedRobot:
    urdf_path: Path
    temp_dir: Path | None
    ee_link: str
    base_link: str
    sphere_path: Path
    collision_link_names: tuple[str, ...] = ()
    self_collision_ignore: dict[str, tuple[str, ...]] = field(default_factory=dict)
    side: str = "right"

    def close(self) -> None:
        if self.urdf_path.exists():
            try:
                self.urdf_path.unlink()
            except OSError:
                pass
        if self.sphere_path.exists():
            try:
                self.sphere_path.unlink()
            except OSError:
                pass
        self.temp_dir = None


# Fixed O6 envelope box in the hand base link frame, per side.  The box covers
# the measured collision meshes at the URDF joint limits (open and closed states).
O6_ENVELOPE_CENTERS: dict[str, tuple[float, float, float]] = {
    "right": (0.0226, 0.0350, 0.0894),
    "left": (0.0226, -0.0351, 0.0884),
}
O6_ENVELOPE_CENTER_M = O6_ENVELOPE_CENTERS["right"]
O6_ENVELOPE_SIZE_M = (0.0907, 0.1561, 0.1808)

# Hand mount from the wrist roll link to the O6 hand base link, per side.
HAND_MOUNTS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "right": ((-0.0225, 0.0, -0.0705), (3.1416, 0.0, 1.5708)),
    "left": ((-0.0225, 0.0, -0.0705), (3.1416, 0.0, -1.5708)),
}

# A7 chains in joint order, per side.  The first two links are fixed base links.
A7_CHAINS: dict[str, tuple[str, ...]] = {
    "right": (
        "Base_Link",
        "Right_Shoulder_Base_Link",
        "Right_Shoulder_Pitch_Link",
        "Right_Shoulder_Roll_Link",
        "Right_Shoulder_Yaw_Link",
        "Right_Elbow_Pitch_Link",
        "Right_Wrist_Yaw_Link",
        "Right_Wrist_Pitch_Link",
        "Right_Wrist_Roll_Link",
        "O6_Envelope_Link",
        "A7_TCP",
    ),
    "left": (
        "Base_Link",
        "Left_Shoulder_Base_Link",
        "Left_Shoulder_Pitch_Link",
        "Left_Shoulder_Roll_Link",
        "Left_Shoulder_Yaw_Link",
        "Left_Elbow_Pitch_Link",
        "Left_Wrist_Yaw_Link",
        "Left_Wrist_Pitch_Link",
        "Left_Wrist_Roll_Link",
        "O6_Envelope_Link",
        "A7_TCP",
    ),
}
A7_CHAIN = A7_CHAINS["right"]

# Explicit conservative collision spheres in the SDK A7 link frames:
# side -> link -> ((center_xyz_m, radius_m), ...).  Arm spheres are a four-sphere
# k-means fit of the arm STL meshes (3 mm margin, all vertices covered).
# The O6 envelope is a 2x2x2 sphere grid covering O6_ENVELOPE_SIZE_M.
A7_COLLISION_SPHERES: dict[str, dict[str, tuple[tuple[tuple[float, float, float], float], ...]]] = {
    "right": {
        "Base_Link": (
            ((0.0000, 0.0000, 0.0000), 0.1200),
        ),
        "Right_Shoulder_Base_Link": (
            ((0.0000, 0.0000, 0.0000), 0.0900),
        ),
        "Right_Shoulder_Pitch_Link": (
            ((0.0119, -0.0877, 0.0071), 0.0651),
            ((0.0099, -0.0638, 0.0083), 0.0628),
            ((-0.0033, -0.0173, 0.0006), 0.0538),
            ((0.0089, -0.0740, -0.0120), 0.0649),
        ),
        "Right_Shoulder_Roll_Link": (
            ((-0.0336, -0.0014, -0.0858), 0.0713),
            ((-0.0734, 0.0023, -0.0002), 0.0662),
            ((0.0026, 0.0223, 0.0021), 0.0716),
            ((-0.0027, -0.0324, -0.0307), 0.0707),
        ),
        "Right_Shoulder_Yaw_Link": (
            ((0.0117, 0.0166, -0.1486), 0.0798),
            ((-0.0215, -0.0060, -0.0117), 0.0722),
            ((0.0249, 0.0130, -0.0127), 0.0736),
            ((0.0095, -0.0176, -0.1500), 0.0763),
        ),
        "Right_Elbow_Pitch_Link": (
            ((-0.0095, 0.0326, -0.0955), 0.0579),
            ((0.0050, -0.0028, -0.0115), 0.0596),
            ((0.0014, 0.0728, -0.0027), 0.0597),
            ((-0.0118, 0.0344, -0.0610), 0.0600),
        ),
        "Right_Wrist_Yaw_Link": (
            ((-0.0026, -0.0270, -0.0584), 0.0569),
            ((-0.0098, 0.0066, -0.0517), 0.0617),
            ((-0.0020, 0.0073, -0.0721), 0.0357),
            ((0.0111, 0.0065, -0.0555), 0.0589),
        ),
        "Right_Wrist_Pitch_Link": (
            ((0.0075, -0.0220, -0.0641), 0.0421),
            ((0.0051, 0.0068, -0.0109), 0.0409),
            ((-0.0260, -0.0206, -0.0792), 0.0406),
            ((-0.0268, -0.0207, -0.0565), 0.0421),
        ),
        "Right_Wrist_Roll_Link": (
            ((0.0042, -0.0000, -0.0035), 0.0329),
            ((-0.1254, 0.0637, -0.0137), 0.0450),
            ((-0.1162, 0.0132, -0.0168), 0.0588),
            ((-0.0226, -0.0006, -0.0607), 0.0625),
        ),
        "O6_Envelope_Link": (
            ((0.0000, -0.0041, 0.0442), 0.0639),
            ((0.0000, -0.0041, 0.1346), 0.0639),
            ((0.0000, 0.0740, 0.0442), 0.0639),
            ((0.0000, 0.0740, 0.1346), 0.0639),
            ((0.0452, -0.0041, 0.0442), 0.0639),
            ((0.0452, -0.0041, 0.1346), 0.0639),
            ((0.0452, 0.0740, 0.0442), 0.0639),
            ((0.0452, 0.0740, 0.1346), 0.0639),
        ),
        "A7_TCP": (
            ((0.0000, 0.0000, 0.0000), 0.0400),
        ),
    },
    "left": {
        # The SDK left Base_Link frame sits at the shoulder base, so the fixed
        # torso base sphere (r=0.12) is not used; the shoulder base sphere
        # covers the mount.
        "Left_Shoulder_Base_Link": (
            ((0.0000, 0.0000, 0.0000), 0.0900),
        ),
        "Left_Shoulder_Pitch_Link": (
            ((0.0095, 0.0675, 0.0124), 0.0605),
            ((0.0117, 0.0678, -0.0102), 0.0680),
            ((-0.0044, 0.0175, -0.0007), 0.0577),
            ((0.0091, 0.0884, 0.0004), 0.0652),
        ),
        "Left_Shoulder_Roll_Link": (
            ((-0.0333, -0.0014, -0.0856), 0.0704),
            ((-0.0739, -0.0157, 0.0189), 0.0685),
            ((0.0028, 0.0031, 0.0011), 0.0649),
            ((-0.0572, 0.0363, -0.0373), 0.0622),
        ),
        "Left_Shoulder_Yaw_Link": (
            ((0.0095, -0.0176, -0.1500), 0.0764),
            ((-0.0064, 0.0299, -0.0100), 0.0596),
            ((-0.0007, -0.0312, -0.0127), 0.0791),
            ((0.0117, 0.0166, -0.1486), 0.0768),
        ),
        "Left_Elbow_Pitch_Link": (
            ((-0.0095, 0.0326, -0.0955), 0.0579),
            ((0.0050, -0.0028, -0.0115), 0.0596),
            ((0.0014, 0.0728, -0.0027), 0.0597),
            ((-0.0118, 0.0344, -0.0610), 0.0600),
        ),
        "Left_Wrist_Yaw_Link": (
            ((0.0152, 0.0265, -0.0581), 0.0417),
            ((0.0102, -0.0071, -0.0538), 0.0632),
            ((-0.0060, -0.0069, -0.0633), 0.0451),
            ((-0.0076, 0.0274, -0.0585), 0.0644),
        ),
        "Left_Wrist_Pitch_Link": (
            ((0.0075, 0.0220, -0.0639), 0.0429),
            ((0.0055, -0.0068, -0.0117), 0.0412),
            ((-0.0268, 0.0212, -0.0714), 0.0417),
            ((-0.0260, 0.0208, -0.0489), 0.0404),
        ),
        "Left_Wrist_Roll_Link": (
            ((0.0042, -0.0000, -0.0035), 0.0329),
            ((-0.1255, -0.0631, -0.0136), 0.0456),
            ((-0.1159, -0.0126, -0.0170), 0.0586),
            ((-0.0222, 0.0000, -0.0610), 0.0631),
        ),
        "O6_Envelope_Link": (
            ((0.0000, -0.0740, 0.0432), 0.0639),
            ((0.0000, -0.0740, 0.1336), 0.0639),
            ((0.0000, 0.0041, 0.0432), 0.0639),
            ((0.0000, 0.0041, 0.1336), 0.0639),
            ((0.0452, -0.0740, 0.0432), 0.0639),
            ((0.0452, -0.0740, 0.1336), 0.0639),
            ((0.0452, 0.0041, 0.0432), 0.0639),
            ((0.0452, 0.0041, 0.1336), 0.0639),
        ),
        "A7_TCP": (
            ((0.0000, 0.0000, 0.0000), 0.0400),
        ),
    },
}

# Link pairs ignored for self-collision, per side: neighbors within two joints,
# plus the TCP against the wrist and hand links.  Pairs that touch or overlap at
# a joint are connected geometry, not self-collision.
A7_SELF_COLLISION_IGNORE: dict[str, dict[str, tuple[str, ...]]] = {
    "right": {
        "Base_Link": ("Right_Shoulder_Base_Link", "Right_Shoulder_Pitch_Link"),
        "Right_Shoulder_Base_Link": ("Right_Shoulder_Pitch_Link", "Right_Shoulder_Roll_Link"),
        "Right_Shoulder_Pitch_Link": ("Right_Shoulder_Roll_Link", "Right_Shoulder_Yaw_Link"),
        "Right_Shoulder_Roll_Link": ("Right_Shoulder_Yaw_Link", "Right_Elbow_Pitch_Link"),
        "Right_Shoulder_Yaw_Link": ("Right_Elbow_Pitch_Link", "Right_Wrist_Yaw_Link"),
        "Right_Elbow_Pitch_Link": ("Right_Wrist_Yaw_Link", "Right_Wrist_Pitch_Link"),
        "Right_Wrist_Yaw_Link": ("Right_Wrist_Pitch_Link", "Right_Wrist_Roll_Link", "A7_TCP"),
        "Right_Wrist_Pitch_Link": ("Right_Wrist_Roll_Link", "O6_Envelope_Link", "A7_TCP"),
        "Right_Wrist_Roll_Link": ("O6_Envelope_Link", "A7_TCP"),
        "O6_Envelope_Link": ("A7_TCP",),
        "A7_TCP": (),
    },
    "left": {
        "Left_Shoulder_Base_Link": ("Left_Shoulder_Pitch_Link", "Left_Shoulder_Roll_Link"),
        "Left_Shoulder_Pitch_Link": ("Left_Shoulder_Roll_Link", "Left_Shoulder_Yaw_Link"),
        "Left_Shoulder_Roll_Link": ("Left_Shoulder_Yaw_Link", "Left_Elbow_Pitch_Link"),
        "Left_Shoulder_Yaw_Link": ("Left_Elbow_Pitch_Link", "Left_Wrist_Yaw_Link"),
        "Left_Elbow_Pitch_Link": ("Left_Wrist_Yaw_Link", "Left_Wrist_Pitch_Link"),
        "Left_Wrist_Yaw_Link": ("Left_Wrist_Pitch_Link", "Left_Wrist_Roll_Link", "A7_TCP"),
        "Left_Wrist_Pitch_Link": ("Left_Wrist_Roll_Link", "O6_Envelope_Link", "A7_TCP"),
        "Left_Wrist_Roll_Link": ("O6_Envelope_Link", "A7_TCP"),
        "O6_Envelope_Link": ("A7_TCP",),
        "A7_TCP": (),
    },
}

# Fixed station scenes in the SDK A7 URDF frame, per side.
# Right: vendor a7_o6_dn110 scene.  The vendor scene places the right shoulder
# pitch joint at (0, -0.147, 1.2) while the SDK URDF places it at
# (0, -0.096, 1.217); the constant offset (0, 0.051, 0.017) aligns the frames.
# The vendor scene places the DN110 on the left-arm side (y=+0.24); the right-arm
# station mirrors it to y=-0.24 before applying the frame offset.
# Left: conveyor_grasp_bundle defaults (conveyor top 0.90, conveyor x 0.45, pipe
# yaw 90 deg, pipe diameter 0.15, length 0.10, wall 0.006).  The vendor scene
# places the left shoulder pitch joint at (0, 0.147, 1.2) while the SDK URDF
# places it at (0, 0.096, 0); the constant offset (0, -0.051, -1.2) aligns them.
FIXED_STATION_FRAME_OFFSET_M = (0.0, 0.051, 0.017)
FIXED_STATION_TABLE_DIMS_M = (0.68, 1.00, 0.05)
FIXED_STATION_TABLE_POSE_XYZ_M = (0.50, 0.051, 0.742)
FIXED_STATION_PIPE_RADIUS_M = 0.0534
FIXED_STATION_PIPE_HEIGHT_M = 0.101
FIXED_STATION_PIPE_POSE_XYZ_M = (0.49, -0.189, 0.8185)

FIXED_STATION_SCENES: dict[str, dict] = {
    "right": {
        "frame_offset_m": FIXED_STATION_FRAME_OFFSET_M,
        "table_dims_m": FIXED_STATION_TABLE_DIMS_M,
        "table_pose_xyz_m": FIXED_STATION_TABLE_POSE_XYZ_M,
        "pipe_shape": "cylinder",
        "pipe_radius_m": FIXED_STATION_PIPE_RADIUS_M,
        "pipe_height_m": FIXED_STATION_PIPE_HEIGHT_M,
        "pipe_offset_m": (0.0, 0.0, 0.0),
        "pipe_pose_xyz_m": FIXED_STATION_PIPE_POSE_XYZ_M,
        "pipe_quat_wxyz": (1.0, 0.0, 0.0, 0.0),
    },
    "left": {
        # The real left-arm grasp-execution waypoints reach a hand-sphere bottom
        # of -0.778 in the SDK left frame; the conveyor top sits 4 cm below it.
        # The U009 elbow rests on the belt near the real grasp TCP (0.192, 0.105,
        # -0.4) with yaw 90 and the 22 deg resting roll.
        "frame_offset_m": (0.0, -0.051, -1.2),
        "table_dims_m": (0.55, 1.80, 0.06),
        "table_pose_xyz_m": (0.45, -0.051, -0.85),
        "pipe_shape": "cuboid",
        "pipe_dims_m": (0.1850, 0.1348, 0.1210),
        "pipe_offset_m": (0.0, 0.0, 0.0605),
        "pipe_pose_xyz_m": (0.19, 0.10, -0.77),
        "pipe_quat_wxyz": (0.69411524, 0.13492233, 0.13492233, 0.69411524),
    },
}


def default_assets(repo_root: Path | None = None, side: str = "right") -> AssetPaths:
    if side not in ("left", "right"):
        raise ValueError("side must be 'left' or 'right'")
    root = (repo_root or Path(__file__).resolve().parents[2]).resolve()
    asset_root = root / "third_party" / "linker-sim-mujoco" / "packages" / "linker-robot-assets" / "src" / "linker_robot_assets" / "assets"
    return AssetPaths(
        repo_root=root,
        arm_urdf=root / "third_party" / "linkerbot-arm-python" / "src" / "linkerbot_arm" / "arm" / "kinetix" / "urdf" / f"a7__{side}.urdf",
        arm_collision_urdf=asset_root / "components" / "arms" / "a7" / "variants" / side / "arm.urdf",
        hand_urdf=asset_root / "components" / "hands" / "linkerhand_o6" / f"linkerhand_o6_{side}.urdf",
        workstation_urdf=asset_root / "workstations" / "a7_o6_dc" / "workstation.urdf",
        pipe_collision_dir=root / "guiji" / "collision" / "dn110mm-U009",
        side=side,
    )


def validate_assets(paths: AssetPaths) -> list[str]:
    missing = []
    for name in ("arm_urdf", "hand_urdf", "workstation_urdf", "pipe_collision_dir"):
        if not getattr(paths, name).exists():
            missing.append(f"{name}={getattr(paths, name)}")
    return missing


def load_joint_limits(urdf_path: Path) -> tuple[tuple[float, float], ...]:
    root = ET.parse(urdf_path).getroot()
    limits = []
    for joint in root.findall("joint"):
        if joint.get("type") != "revolute":
            continue
        limit = joint.find("limit")
        if limit is None or limit.get("lower") is None or limit.get("upper") is None:
            continue
        limits.append((float(limit.get("lower")), float(limit.get("upper"))))
    if len(limits) != 7:
        raise ValueError(f"expected seven A7 revolute limits in {urdf_path}, got {len(limits)}")
    return tuple(limits)


def sphere_yaml(spheres: dict[str, tuple[tuple[tuple[float, float, float], float], ...]] | None = None, side: str = "right") -> str:
    if spheres is None:
        spheres = A7_COLLISION_SPHERES[side]
    lines = ["collision_spheres:"]
    for link, entries in spheres.items():
        lines.append(f"  {link}:")
        for center, radius in entries:
            lines.append(f"    - center: [{center[0]:.4f}, {center[1]:.4f}, {center[2]:.4f}]")
            lines.append(f"      radius: {radius:.4f}")
    return "\n".join(lines) + "\n"


def prepare_robot(
    paths: AssetPaths,
    *,
    side: str | None = None,
    tcp_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    hand_box_center_m: tuple[float, float, float] | None = None,
    hand_box_size_m: tuple[float, float, float] = O6_ENVELOPE_SIZE_M,
    hand_mount_xyz: tuple[float, float, float] | None = None,
    hand_mount_rpy: tuple[float, float, float] | None = None,
) -> PreparedRobot:
    """Create a temporary seven-DOF URDF with a fixed O6 envelope and TCP."""
    side = side or paths.side
    if side not in ("left", "right"):
        raise ValueError("side must be 'left' or 'right'")
    hand_box_center_m = hand_box_center_m or O6_ENVELOPE_CENTERS[side]
    mount_xyz, mount_rpy = HAND_MOUNTS[side]
    hand_mount_xyz = hand_mount_xyz or mount_xyz
    hand_mount_rpy = hand_mount_rpy or mount_rpy
    wrist_link = A7_CHAINS[side][-3]
    wrist_prefix = "R7" if side == "right" else "L7"
    missing = validate_assets(paths)
    if missing:
        raise FileNotFoundError("missing robot assets: " + ", ".join(missing))
    root = ET.parse(paths.arm_urdf).getroot()
    if root.tag != "robot":
        raise ValueError("A7 URDF root must be <robot>")
    if root.find(f".//link[@name='{wrist_link}']") is None:
        raise ValueError(f"A7 URDF must contain {wrist_link}")
    # Keep the SDK URDF's exact Base_Link, joint origins, axes and limits. Map
    # local collision meshes by SDK link name; the SDK package mesh URI is not
    # present in this checkout, so unresolved visual meshes are removed.  The
    # SDK shoulder base link has no local mesh counterpart.
    prefix = "R" if side == "right" else "L"
    mesh_map = {
        A7_CHAINS[side][2]: f"{prefix}1_Link.STL",
        A7_CHAINS[side][3]: f"{prefix}2_Link.STL",
        A7_CHAINS[side][4]: f"{prefix}3_Link.STL",
        A7_CHAINS[side][5]: f"{prefix}4_Link.STL",
        A7_CHAINS[side][6]: f"{prefix}5_Link.STL",
        A7_CHAINS[side][7]: f"{prefix}6_Link.STL",
        A7_CHAINS[side][8]: f"{prefix}7_Link.STL",
    }
    for link in root.findall("link"):
        link_name = link.get("name")
        mapped = mesh_map.get(link_name)
        for geometry in link.findall(".//geometry"):
            mesh = geometry.find("mesh")
            if mesh is None:
                continue
            if mapped is None:
                geometry.remove(mesh)
                continue
            mesh.set("filename", str((paths.arm_collision_urdf.parent / "meshes" / mapped).resolve()))
        for section in list(link):
            if section.tag not in ("visual", "collision"):
                continue
            geometry = section.find("geometry")
            if geometry is None or len(geometry) == 0:
                link.remove(section)

    envelope = ET.Element("link", {"name": "O6_Envelope_Link"})
    collision = ET.SubElement(envelope, "collision")
    ET.SubElement(collision, "origin", {
        "xyz": " ".join(str(float(x)) for x in hand_box_center_m),
        "rpy": "0 0 0",
    })
    geometry = ET.SubElement(collision, "geometry")
    ET.SubElement(geometry, "box", {"size": " ".join(str(float(x)) for x in hand_box_size_m)})
    root.append(envelope)
    mount = ET.Element("joint", {"name": f"{wrist_prefix}_to_O6_Envelope", "type": "fixed"})
    ET.SubElement(mount, "origin", {"xyz": " ".join(str(float(x)) for x in hand_mount_xyz), "rpy": " ".join(str(float(x)) for x in hand_mount_rpy)})
    ET.SubElement(mount, "parent", {"link": wrist_link})
    ET.SubElement(mount, "child", {"link": "O6_Envelope_Link"})
    root.append(mount)

    tcp = ET.Element("link", {"name": "A7_TCP"})
    root.append(tcp)
    tcp_joint = ET.Element("joint", {"name": f"{wrist_prefix}_to_A7_TCP", "type": "fixed"})
    ET.SubElement(tcp_joint, "origin", {"xyz": " ".join(str(float(x)) for x in tcp_offset_m), "rpy": "0 0 0"})
    ET.SubElement(tcp_joint, "parent", {"link": wrist_link})
    ET.SubElement(tcp_joint, "child", {"link": "A7_TCP"})
    root.append(tcp_joint)

    path = paths.repo_root / f".curobo-a7-{os.getpid()}.urdf"
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    sphere_path = paths.repo_root / f".curobo-a7-{os.getpid()}-spheres.yml"
    sphere_path.write_text(sphere_yaml(side=side), encoding="utf-8")
    return PreparedRobot(
        path, paths.repo_root, "A7_TCP", "Base_Link", sphere_path,
        collision_link_names=tuple(A7_COLLISION_SPHERES[side]),
        self_collision_ignore=A7_SELF_COLLISION_IGNORE[side],
        side=side,
    )


def scene_manifest(paths: AssetPaths) -> dict:
    """Return stable asset paths for reports and Viser."""
    scene = FIXED_STATION_SCENES[paths.side]
    return {
        "arm_urdf": str(paths.arm_urdf),
        "arm_collision_urdf": str(paths.arm_collision_urdf),
        "hand_urdf": str(paths.hand_urdf),
        "workstation_urdf": str(paths.workstation_urdf),
        "pipe_collision_dir": str(paths.pipe_collision_dir),
        "side": paths.side,
        "o6_collision_model": "fixed_conservative_envelope",
        "a7_collision_model": "mesh_fitted_spheres",
        "fixed_station_frame_offset_m": list(scene["frame_offset_m"]),
        "dn110_phase_models": {
            "pregrasp": "world_object",
            "contact": "world_object_with_allowed_tool_contact",
            "lift": "attached_object",
        },
    }
