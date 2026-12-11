"""World-frame arm IK on private kinematic data, without contact solving.

Solutions are proposals only: the caller must collision-check their paths.
"""
import time
import numpy as np
import mujoco


class KinematicIK:
    def __init__(self, model, body, joints):
        self.model = model
        self.data = mujoco.MjData(model)
        self.body = body
        self.qa = model.jnt_qposadr[joints]
        self.da = model.jnt_dofadr[joints]
        limits = model.jnt_range[joints]
        self.lo = np.where(model.jnt_limited[joints], limits[:, 0] + 1e-5, -np.inf)
        self.hi = np.where(model.jnt_limited[joints], limits[:, 1] - 1e-5, np.inf)
        self.jp = np.zeros((3, model.nv))
        self.jr = np.zeros((3, model.nv))

    def solve(self, qpos, position, rotation, seeds, max_iters=100, deadline=None):
        m, d = self.model, self.data
        d.qpos[:] = qpos
        target_quat = np.empty(4)
        mujoco.mju_mat2Quat(target_quat, np.asarray(rotation).ravel())
        diff = np.empty(4)
        best = (None, float('inf'), float('inf'))
        best_cost = float('inf')

        def evaluate(q):
            d.qpos[self.qa] = q
            mujoco.mj_kinematics(m, d)
            delta = np.asarray(position) - d.xpos[self.body]
            current = d.xquat[self.body].copy()
            current[1:] *= -1
            mujoco.mju_mulQuat(diff, target_quat, current)
            if diff[0] < 0:
                diff[:] *= -1
            sine = np.linalg.norm(diff[1:])
            angle = 2 * np.arctan2(sine, diff[0])
            rotation_error = diff[1:] * (angle / sine if sine > 1e-12 else 2.)
            pe, re = float(np.linalg.norm(delta)), float(np.linalg.norm(rotation_error))
            return pe + .25 * re, delta, rotation_error, pe, re

        for seed in seeds:
            q = np.clip(seed, self.lo, self.hi)
            damping = .025
            for _ in range(max_iters):
                if deadline is not None and time.monotonic() >= deadline:
                    return best
                cost, ep, er, pe, re = evaluate(q)
                if cost < best_cost:
                    best_cost, best = cost, (q.copy(), pe, re)
                if pe <= .0006 and re <= .012:
                    return q.copy(), pe, re
                mujoco.mj_comPos(m, d)
                mujoco.mj_jacBody(m, d, self.jp, self.jr, self.body)
                J = np.vstack((self.jp[:, self.da], .25 * self.jr[:, self.da]))
                error = np.concatenate((ep, .25 * er))
                step = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(6), error)
                step *= min(1., .2 / max(np.linalg.norm(step), 1e-12))
                for alpha in (1., .5, .25, .125):
                    proposal = np.clip(q + alpha * step, self.lo, self.hi)
                    if evaluate(proposal)[0] < cost - 1e-8:
                        q = proposal
                        damping = max(.0125, damping * .8)
                        break
                else:
                    damping = min(2., damping * 2.)
                    if damping >= 2.:
                        break
        return best


def arm_seeds(q):
    seeds = [np.array(q, copy=True)]
    if len(q) == 7:
        for offset in ([.45,-.55,.15,.95,0,-.4,0], [.45,.55,-.15,-.95,0,.4,0],
                       [-.45,-.55,-.15,.95,0,-.4,0], [-.45,.55,.15,-.95,0,.4,0],
                       [.7,-.8,.25,1.2,0,-.5,0], [.7,.8,-.25,-1.2,0,.5,0]):
            seeds.append(q + np.asarray(offset))
    return seeds
