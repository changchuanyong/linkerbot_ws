"""GPU FK and static collision screening of A7/O6 candidate endpoints."""

from dataclasses import replace
from tempfile import TemporaryDirectory
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import torch
import warp as wp
from curobo.cuda_robot_model.cuda_robot_model import CudaRobotModel
from curobo.types.robot import RobotConfig

from .batch_inputs import hand_mount
from .batch_mesh import PipeMesh
from .model import A7_COLLISION_SPHERES, A7_CHAINS, default_assets, prepare_robot


def tensor(values):
    return torch.as_tensor(values, device="cuda", dtype=torch.float32)


def quaternion_matrix(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), dim=-1).reshape(-1, 3, 3)


def box_distance(local, half):
    delta = local.abs() - half
    return torch.linalg.vector_norm(delta.clamp(min=0), dim=-1) + delta.amax(dim=-1).clamp(max=0)


def ik_robot(data, assets):
    # Use the SDK flange directly at zero offset, as in the fixed 659 benchmark.
    wrist = A7_CHAINS[data.side][-3]
    if not data.tcp.any():
        return RobotConfig.from_basic(str(assets.arm_urdf), "Base_Link", wrist)
    urdf = ET.parse(assets.arm_urdf)
    root = urdf.getroot()
    ET.SubElement(root, "link", {"name": "A7_TCP"})
    joint = ET.SubElement(root, "joint", {"name": "batch_tcp_mount", "type": "fixed"})
    ET.SubElement(joint, "parent", {"link": wrist})
    ET.SubElement(joint, "child", {"link": "A7_TCP"})
    ET.SubElement(joint, "origin", {"xyz": " ".join(map(str, data.tcp)), "rpy": "0 0 0"})
    with TemporaryDirectory(prefix="curobo-batch-ik-") as directory:
        path = Path(directory)/"arm.urdf"
        urdf.write(path, encoding="utf-8")
        return RobotConfig.from_basic(str(path), "Base_Link", "A7_TCP")


class BatchGeometry:
    def __init__(self, root, data):
        if data.object_pose is None:
            raise ValueError("mesh collision screening requires a scene in the input")
        assets = default_assets(root, data.side)
        xyz, rpy = hand_mount(data.side)
        with TemporaryDirectory(prefix="curobo-batch-geometry-") as directory:
            robot = prepare_robot(replace(assets, repo_root=Path(directory)), tcp_offset_m=tuple(data.tcp),
                                  hand_mount_xyz=xyz, hand_mount_rpy=rpy)
            config = RobotConfig.from_dict({"kinematics": {
                "urdf_path": str(robot.urdf_path), "base_link": robot.base_link, "ee_link": robot.ee_link,
                "collision_link_names": list(robot.collision_link_names), "collision_spheres": str(robot.sphere_path),
                "self_collision_ignore": {k: list(v) for k, v in robot.self_collision_ignore.items()},
                "self_collision_buffer": {}, "load_meshes": False}})
            self.kinematics = CudaRobotModel(config.kinematics)
        spheres = A7_COLLISION_SPHERES[data.side]
        links = [name for name in robot.collision_link_names for _ in spheres[name]]
        radii = [radius for link in robot.collision_link_names for _, radius in spheres[link]]
        state = self.kinematics.get_state(tensor([data.seed.tolist()]))
        if (self.kinematics.total_spheres != len(links) or
            not torch.allclose(state.link_spheres_tensor[0, :, 3], tensor(radii), atol=1e-6)):
            raise RuntimeError("unexpected A7/O6 collision sphere layout")
        pairs = [(i, j) for i, a in enumerate(links) for j, b in enumerate(links) if i < j and a != b
                 and b not in robot.self_collision_ignore[a] and a not in robot.self_collision_ignore[b]]
        self.i, self.j = (torch.as_tensor(ids, device="cuda") for ids in zip(*pairs, strict=True))
        self.arm = torch.as_tensor([link not in ("A7_TCP", "O6_Envelope_Link") for link in links], device="cuda")
        self.mesh = PipeMesh(root/"guiji", data.bounds)
        self.object_R = tensor(data.object_pose[:3, :3])
        self.local_center = tensor(data.bounds.mean(0))
        self.object_center = tensor(data.object_pose[:3, 3]) + self.object_R @ self.local_center
        self.half = tensor((data.bounds[1]-data.bounds[0])/2)
        self.belt_center = tensor(data.belt_center)
        self.belt_half = tensor(data.belt_dims/2)
        self.sphere_count = len(links)

    def clearance(self, joints, stage, contact=None):
        state = self.kinematics.get_state(tensor(joints).contiguous())
        spheres = state.link_spheres_tensor
        centers, radii = spheres[..., :3], spheres[..., 3]
        belt_gap = (box_distance(centers-self.belt_center, self.belt_half)-radii).amin(1)
        self_gap = (torch.linalg.vector_norm(centers[:, self.i]-centers[:, self.j], dim=-1)
                    -radii[:, self.i]-radii[:, self.j]).amin(1)
        object_rotation = self.object_R
        object_center = self.object_center
        if stage == "lift":
            contact = tensor(contact)
            relative = quaternion_matrix(state.ee_quaternion) @ contact[:, :3, :3].transpose(1, 2)
            object_rotation = relative @ object_rotation
            offset = (relative @ (object_center-contact[:, :3, 3])[..., None]).squeeze(-1)
            object_center = state.ee_position + offset
            bottom = object_center[:, 2] - (object_rotation[:, 2, :].abs()*self.half).sum(1)
            carried_gap = bottom - self.belt_center[2] - self.belt_half[2]
        else:
            carried_gap = torch.full_like(belt_gap, float("inf"))
        local = (centers-object_center.reshape(-1, 1, 3)) @ object_rotation + self.local_center
        pipe_gap = self.mesh.distance(local) - radii
        if stage != "pre":
            pipe_gap = pipe_gap.masked_fill(~self.arm[None], float("inf"))
        gaps = torch.stack((self_gap, belt_gap, pipe_gap.amin(1), carried_gap), dim=1)
        return gaps.amin(1).cpu().numpy()
