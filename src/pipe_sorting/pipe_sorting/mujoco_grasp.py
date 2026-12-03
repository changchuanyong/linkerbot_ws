"""Contact-driven left A7/O6 rim grasp for the upright DN110 tabletop scene.

Grasp-site offsets, the IK seed, hand preshape and PD gains use the pinned
xiaobing_code rl/a7_pipe_grasp V3 reference. The MJCF's raw qpos0 leaves the
left arm below the table edge, where a joint-space interpolation to the
pre-grasp pose sweeps L7 through the table. Like the reference, the arm starts
at the HOME_LEFT reset pose; every subsequent motion runs through the MJCF
torque actuators.
"""

from pathlib import Path

import mujoco
import numpy as np


FINGERS = ("thumb_cmc_yaw", "thumb_cmc_pitch", "index_mcp_pitch",
           "middle_mcp_pitch", "ring_mcp_pitch", "pinky_mcp_pitch")
GRIP = np.array([.92613996, .50327485, .14344649, .97164065, .97164065, .97164065])
PRESHAPE = GRIP * [1., .55, .45, .75, .75, .75]
IK_SEED = np.array([-.5431, .4757, .5057, 1.4069, -1.1044, -.9200, .6163])
LIFT = np.array([.02460742, .01831826, .105])
HOME_LEFT = np.array([-.45, .35, 0., .95, 0., .10, 0.])


def _rotation(axis, angle):
    vector = np.zeros(3)
    vector[axis] = 1
    quat = np.empty(4)
    matrix = np.empty(9)
    mujoco.mju_axisAngle2Quat(quat, vector, angle)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


class SimBackend:
    """A deterministic free-body experiment for the vendor DN110 scene."""

    def __init__(self, model_path):
        self.model = mujoco.MjModel.from_xml_path(str(Path(model_path).resolve()))
        self.data = mujoco.MjData(self.model)
        self.step_seconds = self.model.opt.timestep
        m = self.model
        self.pipe = m.body("dn110_pipe").id
        joint = m.joint("dn110_free_joint")
        if joint.type[0] != mujoco.mjtJoint.mjJNT_FREE or joint.bodyid[0] != self.pipe:
            raise ValueError("The DN110 body requires its original free joint")
        self.pipe_velocity = joint.dofadr[0]
        self.site = m.site("left_grasp_center").id
        self.table = m.geom("table_top").id
        self.arm = np.array([m.actuator(f"arm_left_L{i}_Joint_act").id for i in range(1, 8)])
        self.hand = np.array([m.actuator(f"hand_left_lh_{name}_act").id for name in FINGERS])
        self.kp = np.empty(m.nu)
        self.kd = np.empty(m.nu)
        for index in range(m.nu):
            name = m.actuator(index).name
            if name.startswith("arm_"):
                axis = int(name.split("_")[2][1:]) - 1
                self.kp[index] = (800, 800, 500, 500, 300, 300, 200)[axis]
                self.kd[index] = (40, 40, 25, 25, 15, 10, 8)[axis]
            elif name.startswith("hand_"):
                self.kp[index], self.kd[index] = 2., .06
            else:
                raise ValueError(f"Unsupported actuator {name}")
        self.joints = m.actuator_trnid[:, 0]
        self.q = m.jnt_qposadr[self.joints]
        self.v = m.jnt_dofadr[self.joints]
        self.geometry_bodies = [m.body(int(i)).name for i in m.geom_bodyid]
        self.force = np.empty(6)
        # Reset the left arm to the reference home pose before capturing targets;
        # qpos0 would start below the table edge and cannot approach cleanly.
        self.data.qpos[self.q[self.arm]] = HOME_LEFT
        mujoco.mj_forward(m, self.data)
        self.target = self.data.qpos[self.q].copy()

    def _ik(self, xyz, rotation, seed):
        # All numerical IK iterations use scratch data, separate from the integrator.
        m = self.model
        d = self.scratch
        joints = self.joints[self.arm]
        qpos, dofs = self.q[self.arm], self.v[self.arm]
        d.qpos[qpos] = seed
        jp, jr = np.empty((3, m.nv)), np.empty((3, m.nv))
        for _ in range(80):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            current = d.site_xmat[self.site].reshape(3, 3)
            error_xyz = xyz - d.site_xpos[self.site]
            if np.linalg.norm(error_xyz) < .00015 and np.linalg.norm(current - rotation) < .0015:
                return d.qpos[qpos].copy()
            error_rot = .5 * np.cross(current.T, rotation.T).sum(axis=0)
            mujoco.mj_jacSite(m, d, jp, jr, self.site)
            jac = np.vstack([jp[:, dofs], .25 * jr[:, dofs]])
            error = np.r_[error_xyz, .25 * error_rot]
            dq = jac.T @ np.linalg.solve(jac @ jac.T + .00004 * np.eye(6), error)
            d.qpos[qpos] = np.clip(d.qpos[qpos] + np.clip(dq, -.12, .12),
                                   m.jnt_range[joints, 0] + .015, m.jnt_range[joints, 1] - .015)
        raise RuntimeError(f"Unreachable simulation grasp waypoint {xyz.tolist()}")

    def prepare(self):
        m, d = self.model, self.data
        mujoco.mj_forward(m, d)
        self.scratch = mujoco.MjData(m)
        mujoco.mj_forward(m, self.scratch)
        base_rot = self.scratch.site_xmat[self.site].reshape(3, 3).copy()
        rotation = _rotation(1, -.70 + .11350047) @ base_rot
        self.table_z = float(d.geom_xpos[self.table, 2] + m.geom_size[self.table, 2])
        self._move(self.target[self.arm], np.zeros(6), .20)
        self.initial = d.xpos[self.pipe].copy()
        if not self._contacts()[2] > .01:
            raise RuntimeError("The DN110 must initially be supported by the tabletop")
        point = self.initial + [-.07190944, .065, .00708362]
        self.waypoints = []
        seed = IK_SEED
        for dz, lift_fraction in ((.065, 0), (.0325, 0), (0, 0), (0, .5), (0, 1)):
            xyz = point + [0, 0, dz] + lift_fraction * LIFT
            yaw = .54183726 - .00773681 * lift_fraction
            seed = self._ik(xyz, _rotation(2, yaw) @ rotation, seed)
            self.waypoints.append(seed)

    def _contacts(self):
        thumb = fingers = support = 0.
        for i, contact in enumerate(self.data.contact):
            a, b = self.geometry_bodies[contact.geom1], self.geometry_bodies[contact.geom2]
            mujoco.mj_contactForce(self.model, self.data, i, self.force)
            normal = float(self.force[0])
            if normal <= .00001:
                continue
            if "dn110_pipe" in (a, b):
                other = b if a == "dn110_pipe" else a
                if other.startswith("hand_left_lh_thumb"):
                    thumb += normal
                elif other.startswith(tuple("hand_left_lh_" + n for n in ("index", "middle", "ring", "pinky"))):
                    fingers += normal
                elif other == "table":
                    support += normal
                elif other != "hand_left_lh_hand_base_link" and normal > .01:
                    raise RuntimeError(f"Unexpected DN110 contact with {other} at {self.data.time:.3f}s")
            elif normal > .01 and any(n.startswith(("arm_", "hand_")) for n in (a, b)):
                raise RuntimeError(f"Robot collision {a} / {b} at {self.data.time:.3f}s")
        return thumb, fingers, support

    def _move(self, arm, hand, seconds, check=None):
        start = self.target.copy()
        goal = start.copy()
        goal[self.arm], goal[self.hand] = arm, hand
        steps = max(1, round(seconds / self.step_seconds))
        m, d = self.model, self.data
        for i in range(1, steps + 1):
            u = i / steps
            self.target = start + u*u*(3-2*u) * (goal - start)
            torque = self.kp * (self.target - d.qpos[self.q]) - self.kd * d.qvel[self.v] + d.qfrc_bias[self.v]
            d.ctrl[:] = np.clip(torque, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])
            mujoco.mj_step(m, d)
            mujoco.mj_forward(m, d)
            if d.warning.number.any() or not np.isfinite(d.qvel).all():
                raise RuntimeError("Invalid simulation dynamics")
            contacts = self._contacts()
            if check:
                check(contacts)

    def open_hand(self):
        self._move(self.target[self.arm], np.zeros(6), .25)

    def approach(self):
        self._move(self.waypoints[0], np.zeros(6), 3.)
        self._move(self.waypoints[0], PRESHAPE, .48)

    def descend(self):
        for q in self.waypoints[1:3]:
            self._move(q, PRESHAPE, .56)

    def close_hand(self):
        self._move(self.waypoints[2], GRIP, .64)
        thumb, fingers, _ = self._contacts()
        if min(thumb, fingers) <= .03:
            raise RuntimeError(f"No bilateral rim grip: thumb={thumb:.3f} N, fingers={fingers:.3f} N")

    def lift(self):
        for q in self.waypoints[3:]:
            self._move(q, GRIP, .60)

    def verify_lift(self):
        def check(contacts):
            thumb, fingers, support = contacts
            d = self.data
            z = d.xpos[self.pipe, 2]
            cos_tilt = np.clip(d.xmat[self.pipe, 8], -1., 1.)
            bottom = z - .0505 * abs(cos_tilt) - .060 * np.sqrt(1 - cos_tilt**2)
            speed = np.linalg.norm(d.qvel[self.pipe_velocity:self.pipe_velocity + 3])
            self.evidence = dict(lift_m=float(z-self.initial[2]), clearance_m=float(bottom-self.table_z),
                                 tilt_deg=float(np.degrees(np.arccos(cos_tilt))), speed_m_s=float(speed),
                                 thumb_force_n=thumb, finger_force_n=fingers, table_force_n=support)
            if not (min(thumb, fingers) > .03 and support <= .01 and self.evidence["lift_m"] >= .050
                    and bottom-self.table_z >= .008 and self.evidence["tilt_deg"] < 30. and speed < .20):
                raise RuntimeError(f"Free-body lift failed: {self.evidence}")

        start = self.data.time
        self._move(self.waypoints[-1], GRIP, .4, check=check)
        return dict(self.evidence, hold_s=float(self.data.time-start))

    def finish(self):
        """Stop the integrator after the verified hold."""

    def abort(self):
        """A stopped, isolated integrator cannot continue moving the simulated arm."""
