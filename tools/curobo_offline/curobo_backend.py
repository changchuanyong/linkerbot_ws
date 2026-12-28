"""Optional CuRobo backend and collision checker.

The imports are deliberately lazy so the repository's normal SDK and test
environments remain usable without CUDA, PyTorch or CuRobo installed.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from .model import (
    A7_COLLISION_SPHERES,
    AssetPaths,
    FIXED_STATION_SCENES,
    PreparedRobot,
    load_joint_limits,
    prepare_robot,
)
from .types import Scenario, Trajectory
from .validator import CollisionSample


LIFT_STAGES = frozenset({"lift"})
CONTACT_STAGES = frozenset({"contact", "descend"})
ALLOWED_TOOL_CONTACT_LINKS = frozenset({"O6_Envelope_Link", "A7_TCP"})


class CuroboUnavailable(RuntimeError):
    pass


def _quat_matrix(quat_wxyz) -> np.ndarray:
    w, x, y, z = (float(v) for v in quat_wxyz)
    return np.asarray([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=float)


def fixed_station_world(side: str = "right", include_pipe: bool = True) -> dict:
    """Fixed-station collision world in the SDK A7 URDF frame for one side.

    The table and DN110 poses come from the side's scene shifted by the model
    frame offset so the shoulder pitch joint aligns with the SDK URDF.  The pipe is
    a cylinder; CuRobo's world collision checker converts it to its oriented
    bounding box.
    """
    scene = FIXED_STATION_SCENES[side]
    model: dict = {
        "cuboid": {"fixed_table": {
            "dims": list(scene["table_dims_m"]),
            "pose": [*scene["table_pose_xyz_m"], 1.0, 0.0, 0.0, 0.0],
        }},
    }
    if include_pipe:
        if scene["pipe_shape"] == "cylinder":
            model["cylinder"] = {"dn110_pipe": {
                "radius": scene["pipe_radius_m"],
                "height": scene["pipe_height_m"],
                "pose": [*scene["pipe_pose_xyz_m"], *scene["pipe_quat_wxyz"]],
            }}
        else:
            rotation = _quat_matrix(scene["pipe_quat_wxyz"])
            offset = rotation @ np.asarray(scene["pipe_offset_m"], dtype=float)
            center = np.asarray(scene["pipe_pose_xyz_m"], dtype=float) + offset
            model["cuboid"]["dn110_pipe"] = {
                "dims": list(scene["pipe_dims_m"]),
                "pose": [*(float(v) for v in center), *scene["pipe_quat_wxyz"]],
            }
    return model


def _pose_matrix(pose: Any) -> tuple[np.ndarray, np.ndarray]:
    """Rotation matrix and translation from an SDK xyz/rx/ry/rz pose."""
    x, y, z, rx, ry, rz = (float(v) for v in pose)
    return Rotation.from_euler("zyx", [rz, ry, rx]).as_matrix(), np.asarray([x, y, z], dtype=float)


def _box_sdf(points: np.ndarray, center: np.ndarray, half: np.ndarray) -> np.ndarray:
    """Signed distance from points to an axis-aligned box (positive outside)."""
    delta = np.abs(points - center) - half
    return np.linalg.norm(np.maximum(delta, 0.0), axis=1) + np.minimum(np.max(delta, axis=1), 0.0)


def _obb_vs_box_clearance(
    rotation: np.ndarray,
    translation: np.ndarray,
    half: np.ndarray,
    box_center: np.ndarray,
    box_half: np.ndarray,
) -> float:
    """Minimum vertex-to-box distance between an oriented box and an axis-aligned box."""
    corners = np.asarray(
        [(sx, sy, sz) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)]
    )
    oriented = translation + (corners * half) @ rotation.T
    distance = float(np.min(_box_sdf(oriented, box_center, box_half)))
    axis_aligned = box_center + corners * box_half
    local = (axis_aligned - translation) @ rotation
    return min(distance, float(np.min(_box_sdf(local, np.zeros(3), half))))


def evaluate_clearance(
    positions: np.ndarray,
    radii: np.ndarray,
    sphere_links: tuple[str, ...],
    self_pairs: tuple[np.ndarray, np.ndarray],
    stage: str,
    *,
    table_center: np.ndarray,
    table_half: np.ndarray,
    pipe_center: np.ndarray,
    pipe_half: np.ndarray,
    grasp_tcp_pose: tuple[float, ...] | None = None,
    tcp_pose: tuple[float, ...] | None = None,
    pipe_rotation: np.ndarray | None = None,
    pipe_offset: np.ndarray | None = None,
) -> tuple[float | None, str | None]:
    """Minimum non-contact clearance and closest pair for one DN110 stage.

    Pregrasp treats the pipe as a world obstacle for every sphere. Contact
    allows the tool (O6 envelope and TCP) to touch the world pipe. Lift moves
    the pipe rigidly with the TCP from the contact pose and forbids pipe-table
    contact.
    """
    pipe_rotation = np.eye(3) if pipe_rotation is None else np.asarray(pipe_rotation, dtype=float)
    pipe_offset = np.zeros(3) if pipe_offset is None else np.asarray(pipe_offset, dtype=float)
    tool_mask = np.asarray([link in ALLOWED_TOOL_CONTACT_LINKS for link in sphere_links], dtype=bool)
    candidates: list[tuple[float, str]] = []
    first, second = self_pairs
    if len(first):
        gaps = (
            np.linalg.norm(positions[first] - positions[second], axis=1)
            - radii[first] - radii[second]
        )
        index = int(np.argmin(gaps))
        candidates.append((float(gaps[index]), f"{sphere_links[first[index]]}-{sphere_links[second[index]]}"))
    table_gaps = _box_sdf(positions, table_center, table_half) - radii
    index = int(np.argmin(table_gaps))
    candidates.append((float(table_gaps[index]), f"{sphere_links[index]}-fixed_table"))
    if stage in LIFT_STAGES:
        if grasp_tcp_pose is None or tcp_pose is None:
            return None, "attached_pipe_requires_contact_pose"
        rotation_tcp, translation_tcp = _pose_matrix(tcp_pose)
        rotation_contact, translation_contact = _pose_matrix(grasp_tcp_pose)
        # The pipe starts at its world pose and moves rigidly with the TCP.
        rotation_pipe = rotation_tcp @ rotation_contact.T @ pipe_rotation
        translation_pipe = translation_tcp + rotation_tcp @ (
            rotation_contact.T @ (pipe_center - translation_contact)
        )
        local = (positions - translation_pipe) @ rotation_pipe - pipe_offset
        pipe_gaps = _box_sdf(local, np.zeros(3), pipe_half) - radii
        mask = ~tool_mask
        if mask.any():
            index = int(np.argmin(np.where(mask, pipe_gaps, np.inf)))
            candidates.append((float(pipe_gaps[index]), f"{sphere_links[index]}-dn110_pipe"))
        candidates.append((
            _obb_vs_box_clearance(
                rotation_pipe, translation_pipe + rotation_pipe @ pipe_offset,
                pipe_half, table_center, table_half,
            ),
            "dn110_pipe-fixed_table",
        ))
    else:
        local = (positions - pipe_center) @ pipe_rotation - pipe_offset
        pipe_gaps = _box_sdf(local, np.zeros(3), pipe_half) - radii
        if stage in CONTACT_STAGES:
            mask = ~tool_mask
            if mask.any():
                index = int(np.argmin(np.where(mask, pipe_gaps, np.inf)))
                candidates.append((float(pipe_gaps[index]), f"{sphere_links[index]}-dn110_pipe"))
        else:
            index = int(np.argmin(pipe_gaps))
            candidates.append((float(pipe_gaps[index]), f"{sphere_links[index]}-dn110_pipe"))
    return min(candidates, key=lambda item: item[0])


class CuroboBackend:
    def __init__(self, *, assets: AssetPaths, tcp_offset_m: tuple[float, float, float], device: str = "cuda", side: str = "right"):
        try:
            import torch
            import warp as wp
            from curobo.types.base import TensorDeviceType
            from curobo.types.robot import JointState, RobotConfig
            from curobo.types.math import Pose
            from curobo.geom.types import WorldConfig
            from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig, MotionGenPlanConfig
            try:
                from curobo.wrap.model.curobo_robot_world import CuroboRobotWorld
            except ImportError:
                from curobo.wrap.model.robot_world import RobotWorld as CuroboRobotWorld
            if not hasattr(wp, "torch") and hasattr(wp, "device_from_torch"):
                class _WarpTorchShim:
                    device_from_torch = staticmethod(wp.device_from_torch)
                wp.torch = _WarpTorchShim()
        except Exception as exc:  # pragma: no cover - depends on Spark environment
            raise CuroboUnavailable(f"CuRobo/PyTorch import failed: {exc}") from exc
        self.torch = torch
        self.Pose = Pose
        self.JointState = JointState
        self.WorldConfig = WorldConfig
        self.MotionGenPlanConfig = MotionGenPlanConfig
        self.device = device
        self.side = side
        self.interpolation_dt = 0.01
        self.prepared: PreparedRobot = prepare_robot(assets, side=side, tcp_offset_m=tcp_offset_m)
        self.joint_limits = load_joint_limits(assets.arm_urdf)
        self.warmup_time_s = None
        tensor_args = TensorDeviceType(device=device)
        robot_cfg = RobotConfig.from_dict({
            "kinematics": {
                "urdf_path": str(self.prepared.urdf_path),
                "base_link": self.prepared.base_link,
                "ee_link": self.prepared.ee_link,
                "collision_link_names": list(self.prepared.collision_link_names),
                "collision_spheres": str(self.prepared.sphere_path),
                "self_collision_ignore": {
                    link: list(links) for link, links in self.prepared.self_collision_ignore.items()
                },
                "self_collision_buffer": {},
                "load_meshes": False,
            }
        }, tensor_args=tensor_args)
        self.world_model = fixed_station_world(side=side, include_pipe=True)
        try:
            world_config = CuroboRobotWorld.load_from_config(
                robot_cfg, world_model=self.world_model, tensor_args=tensor_args
            )
        except TypeError:
            world_config = CuroboRobotWorld.load_from_config(
                robot_cfg, world_model=self.world_model
            )
        self.robot_world = CuroboRobotWorld(world_config)
        self.total_spheres = int(getattr(self.robot_world.kinematics, "total_spheres", 0))
        expected_spheres = sum(len(entries) for entries in A7_COLLISION_SPHERES[side].values())
        if self.total_spheres != expected_spheres:
            self.close()
            raise CuroboUnavailable(
                f"CuRobo loaded {self.total_spheres} collision spheres, expected {expected_spheres}"
            )
        self._sphere_links = tuple(
            link for link in self.prepared.collision_link_names
            for _ in A7_COLLISION_SPHERES[side][link]
        )
        ignore = {
            frozenset((link, other))
            for link, others in self.prepared.self_collision_ignore.items()
            for other in others
        }
        first, second = [], []
        for index in range(len(self._sphere_links)):
            for other in range(index + 1, len(self._sphere_links)):
                links = frozenset((self._sphere_links[index], self._sphere_links[other]))
                if len(links) == 2 and links not in ignore:
                    first.append(index)
                    second.append(other)
        self._self_pair_first = np.asarray(first, dtype=int)
        self._self_pair_second = np.asarray(second, dtype=int)
        self._tool_mask = np.asarray(
            [link in ALLOWED_TOOL_CONTACT_LINKS for link in self._sphere_links], dtype=bool
        )
        scene = FIXED_STATION_SCENES[side]
        self._table_center = np.asarray(scene["table_pose_xyz_m"], dtype=float)
        self._table_half = np.asarray(scene["table_dims_m"], dtype=float) / 2.0
        self._pipe_center = np.asarray(scene["pipe_pose_xyz_m"], dtype=float)
        if scene["pipe_shape"] == "cylinder":
            self._pipe_half = np.asarray(
                (scene["pipe_radius_m"], scene["pipe_radius_m"], scene["pipe_height_m"] / 2.0),
                dtype=float,
            )
        else:
            self._pipe_half = np.asarray(scene["pipe_dims_m"], dtype=float) / 2.0
        self._pipe_rotation = _quat_matrix(scene["pipe_quat_wxyz"])
        self._pipe_offset = np.asarray(scene["pipe_offset_m"], dtype=float)
        self._world_has_pipe = True
        self._grasp_tcp_pose: tuple[float, ...] | None = None
        try:
            config = MotionGenConfig.load_from_robot_config(
                robot_cfg, world_model=self.world_model, tensor_args=tensor_args,
                interpolation_dt=self.interpolation_dt,
            )
        except TypeError:
            config = MotionGenConfig.load_from_robot_config(
                robot_cfg, tensor_args=tensor_args, interpolation_dt=self.interpolation_dt
            )
        self.motion_gen = MotionGen(config)
        self.phase_models = {
            "pregrasp": "dn110_world_object",
            "approach": "dn110_world_object",
            "contact": "dn110_world_object_allowed_tool_contact",
            "descend": "dn110_world_object_allowed_tool_contact",
            "lift": "dn110_attached_to_tcp",
        }
        self.last_gpu_memory = {
            "gpu_memory_peak_allocated_bytes": None,
            "gpu_memory_peak_reserved_bytes": None,
        }
        started = time.perf_counter()
        self.motion_gen.warmup(enable_graph=True)
        self.warmup_time_s = time.perf_counter() - started

    def close(self) -> None:
        self.prepared.close()

    def begin_scenario(self, scenario: Scenario) -> None:
        """Record the contact TCP pose and restore the world obstacle set."""
        self._grasp_tcp_pose = None
        for segment in scenario.segments:
            if segment.name in CONTACT_STAGES:
                self._grasp_tcp_pose = tuple(float(value) for value in segment.target_pose_zyx)
        self._set_world(include_pipe=True)

    def _set_world(self, *, include_pipe: bool) -> None:
        if self._world_has_pipe == include_pipe:
            return
        world = self.WorldConfig.from_dict(fixed_station_world(side=self.side, include_pipe=include_pipe))
        self.motion_gen.update_world(world)
        try:
            self.robot_world.update_world(world)
        except Exception:
            pass
        self._world_has_pipe = include_pipe

    def _pose_from_state(self, state: Any) -> tuple[float, ...]:
        position = state.ee_position[0].detach().cpu().numpy()
        quaternion_wxyz = state.ee_quaternion[0].detach().cpu().numpy()
        quaternion_xyzw = np.asarray([quaternion_wxyz[1], quaternion_wxyz[2], quaternion_wxyz[3], quaternion_wxyz[0]])
        euler_zyx = Rotation.from_quat(quaternion_xyzw).as_euler("zyx")[::-1]
        return tuple(float(x) for x in (*position, *euler_zyx))

    def fk(self, joints: np.ndarray) -> tuple[float, ...]:
        q = self.torch.as_tensor(np.asarray(joints, dtype=float), dtype=self.torch.float32, device=self.device).reshape(1, -1)
        state = self.robot_world.kinematics.compute_kinematics_from_joint_position(q)
        return self._pose_from_state(state)

    def plan_segment(self, start_joints: np.ndarray, target_pose_zyx: tuple[float, ...], stage: str) -> tuple[Trajectory, float]:
        self._set_world(include_pipe=stage not in LIFT_STAGES)
        start_joints = np.asarray(start_joints, dtype=float)
        rotation = Rotation.from_euler("zyx", target_pose_zyx[3:][::-1]).as_quat()
        quat_wxyz = np.asarray([rotation[3], rotation[0], rotation[1], rotation[2]], dtype=float)
        tensor = self.torch.as_tensor(start_joints, dtype=self.torch.float32, device=self.device).reshape(1, -1)
        goal = self.Pose(
            position=self.torch.as_tensor(target_pose_zyx[:3], dtype=self.torch.float32, device=self.device).reshape(1, 3),
            quaternion=self.torch.as_tensor(quat_wxyz, dtype=self.torch.float32, device=self.device).reshape(1, 4),
        )
        start_state = self.JointState.from_position(tensor)
        if self.device.startswith("cuda") and self.torch.cuda.is_available():
            self.torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        result = self.motion_gen.plan_single(start_state, goal, self.MotionGenPlanConfig(enable_graph=True, enable_opt=True))
        planning_time = time.perf_counter() - started
        success = bool(result.success.item()) if hasattr(result.success, "item") else bool(result.success)
        if not success:
            raise RuntimeError(f"CuRobo failed to plan {stage}: {getattr(result, 'status', 'unknown status')}")
        plan = result.get_interpolated_plan()
        q = plan.position.detach().cpu().numpy()
        if q.ndim == 3:
            q = q[0]
        time_s = None
        if hasattr(plan, "time") and plan.time is not None:
            time_s = plan.time.detach().cpu().numpy().reshape(-1)
        elif hasattr(plan, "dt") and plan.dt is not None:
            dt = float(plan.dt)
            time_s = np.arange(len(q), dtype=float) * dt
        else:
            # JointState plans carry no timestamp; interpolated samples are
            # spaced by the configured interpolation_dt.
            time_s = np.arange(len(q), dtype=float) * self.interpolation_dt
        if self.device.startswith("cuda") and self.torch.cuda.is_available():
            self.last_gpu_memory = {
                "gpu_memory_peak_allocated_bytes": int(self.torch.cuda.max_memory_allocated()),
                "gpu_memory_peak_reserved_bytes": int(self.torch.cuda.max_memory_reserved()),
            }
        tcp_poses = np.asarray([self.fk(row) for row in q], dtype=float)
        return Trajectory(q, time_s, tuple(stage for _ in q), "curobo", target_pose_zyx, tcp_poses, {"status": "success"}), planning_time

    def plan_scenario(self, scenario: Scenario) -> tuple[dict[str, Trajectory], float]:
        current = np.asarray(scenario.start_joints, dtype=float)
        output = {}
        total = 0.0
        for segment in scenario.segments:
            plan, elapsed = self.plan_segment(current, segment.target_pose_zyx, segment.name)
            output[segment.name] = plan
            total += elapsed
            current = plan.q[-1]
        return output, total

    def collision_checker(self, _q: np.ndarray, _stage: str) -> CollisionSample:
        mode = self.phase_models.get(_stage, "dn110_world_object")
        try:
            q = self.torch.as_tensor(np.asarray(_q, dtype=float), dtype=self.torch.float32, device=self.device).reshape(1, -1)
            state = self.robot_world.get_kinematics(q)
            spheres = state.link_spheres_tensor.reshape(-1, 4).detach().cpu().numpy().astype(float)
            tcp_pose = self._pose_from_state(state)
        except Exception as exc:  # pragma: no cover - CuRobo-version-specific
            return CollisionSample(False, None, f"collision_checker_error:{type(exc).__name__}:{exc}", mode, False)
        clearance, pair = evaluate_clearance(
            spheres[:, :3], spheres[:, 3], self._sphere_links,
            (self._self_pair_first, self._self_pair_second), _stage,
            table_center=self._table_center, table_half=self._table_half,
            pipe_center=self._pipe_center, pipe_half=self._pipe_half,
            grasp_tcp_pose=self._grasp_tcp_pose, tcp_pose=tcp_pose,
            pipe_rotation=self._pipe_rotation, pipe_offset=self._pipe_offset,
        )
        if clearance is None:
            return CollisionSample(False, None, pair, mode, False)
        return CollisionSample(bool(clearance < 0.0), float(clearance), pair, mode, True)
