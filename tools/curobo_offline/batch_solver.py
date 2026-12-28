"""Interchangeable batch IK solvers with an isolated SDK process."""

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from .model import default_assets, load_joint_limits
from .sdk_backend import _candidate_seeds


class SdkBatch:
    def __init__(self, root, data, count, workers, python):
        tools = Path(__file__).resolve().parents[1]
        vendor = root/"third_party"
        paths = [tools, vendor/"linkerbot-arm-python/src", vendor/"linkerbot-transport/src",
                 Path("/opt/ros/jazzy/lib/python3.12/site-packages")]
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, paths))}
        self.child = subprocess.Popen([str(python or sys.executable), "-m", "curobo_offline.batch_sdk"],
                                      cwd=root, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      text=True, encoding="utf-8")
        self._send(dict(side=data.side, tcp=data.tcp.tolist(), seeds=count, workers=workers))

    def _send(self, data):
        self.child.stdin.write(json.dumps(data, allow_nan=False)+"\n")
        self.child.stdin.flush()

    def solve(self, targets, primary):
        self._send(dict(targets=targets.tolist(), primary=primary.tolist()))
        answer = self.child.stdout.readline()
        if not answer:
            raise RuntimeError("SDK worker ended before responding. Check the SDK venv and stderr.")
        values = json.loads(answer)
        indices = [i for i, q in enumerate(values) if q is not None]
        joints = np.zeros((len(values), 1, 7))
        valid = np.zeros((len(values), 1), dtype=bool)
        if indices:
            joints[indices, 0] = np.array([values[i] for i in indices])
            valid[indices, 0] = True
        return joints, valid

    def close(self):
        self.child.stdin.close()
        try:
            self.child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.child.terminate()
            self.child.wait(timeout=10)
        finally:
            self.child.stdout.close()


class GpuBatch:
    def __init__(self, root, data, count):
        from collections import OrderedDict
        from types import SimpleNamespace
        import torch
        import warp as wp
        from curobo.types.math import Pose
        from curobo.wrap.reacher.ik_solver import IKSolverConfig, IKSolver
        from .batch_geometry import ik_robot, quaternion_matrix, tensor

        if not hasattr(wp, "torch"):
            wp.torch = SimpleNamespace(device_from_torch=wp.device_from_torch)
        self.torch = torch
        self.pose = Pose
        self.tensor = tensor
        self.rotation_matrix = quaternion_matrix
        self.solver_class = IKSolver
        self.config_class = IKSolverConfig
        self.count = count
        assets = default_assets(root, data.side)
        limits = load_joint_limits(assets.arm_urdf)
        bounds = np.asarray(limits)
        if np.any(data.seed < bounds[:, 0]) or np.any(data.seed > bounds[:, 1]):
            raise ValueError("start_joints exceed A7 joint limits")
        self.limits = tensor(limits)
        self.initial = tensor(_candidate_seeds(data.seed, limits, count))
        self.robot = ik_robot(data, assets)
        self.solvers = OrderedDict()

    def _solver(self, size):
        if size in self.solvers:
            self.solvers.move_to_end(size)
            return self.solvers[size]
        # CUDA graphs bind the batch shape. Bound the number of cached graphs.
        if len(self.solvers) >= 8:
            self.solvers.popitem(last=False)
        config = self.config_class.load_from_robot_config(self.robot, num_seeds=self.count,
            position_threshold=.001, rotation_threshold=.005, self_collision_check=False,
            self_collision_opt=False, high_precision=True, use_cuda_graph=True, use_fixed_samples=True)
        self.solvers[size] = self.solver_class(config)
        return self.solvers[size]

    def solve(self, targets, primary):
        p = np.ascontiguousarray(targets[:, :3, 3])
        quat = np.roll(Rotation.from_matrix(targets[:, :3, :3]).as_quat(), 1, axis=1)
        goal = self.pose(position=self.tensor(p), quaternion=self.tensor(quat))
        seeds = self.initial[None].repeat(len(targets), 1, 1)
        seeds[:, 0] = self.tensor(primary)
        solver = self._solver(len(targets))
        result = solver.solve_batch(goal, seed_config=seeds, return_seeds=self.count,
                                    retract_config=seeds[:, 0].contiguous())
        joints = result.solution.detach().clone()
        valid = result.success.clone()
        ids, slots = self.torch.where(valid)
        if len(ids):
            q = joints[ids, slots]
            state = solver.fk(q)
            target = self.tensor(targets)[ids]
            pe = self.torch.linalg.vector_norm(state.ee_position-target[:, :3, 3], dim=1)
            re = self.torch.linalg.matrix_norm(self.rotation_matrix(state.ee_quaternion)-target[:, :3, :3], dim=(1, 2))
            re = 2*self.torch.asin((re/(2*np.sqrt(2))).clamp(max=1))
            valid[ids, slots] = ((pe <= .001) & (re <= .01) &
                                (q >= self.limits[:, 0]).all(1) & (q <= self.limits[:, 1]).all(1))
        return joints.cpu().numpy(), valid.cpu().numpy()

    def close(self):
        self.solvers.clear()
