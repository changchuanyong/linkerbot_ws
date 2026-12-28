"""ArmHost/results over the LinkerBot A7 + O6 controller and one Orbbec view.

Mirrors the upstream real/franka/robolab.py bridge contract (RealBackend +
RoboLabRealHost) so the released checkpoints' robot.* API transfers unchanged.
Differences forced by the hardware: O6 is a six-finger hand driven by binary
open/close presets (no pad-advance compensation), one head camera only, and
goto executes guarded MoveL segments with multi-seed IK preflight.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

from ...benches.armhost import ArmHost, HOLD_MIN_M, opening_of, point_of, speed_of, vector_of, brief
from ...benches import results as R
from ...benches.pose import shown_angles, turn_deg
from ...errors import Refused
from ...kernel.host import CallFailed
from ...vision.rgbd import DepthScene
from .controller import MotionDisabled
from .gripper_map import opening_from_percent, width_from_opening
from .table_guard import GuardRefused

CALLS = ('goto', 'arc', 'gripper', 'home', 'wait', 'find', 'measure', 'to_world',
         'to_pixel', 'task', 'state', 'image', 'depth', 'look', 'camera', 'things')
MOTIONS = ('goto', 'arc', 'gripper', 'home')
MAX_SPEED_M_S = 0.15
MIN_SPEED_M_S = 0.01


class LinkerBotBackend:
    def __init__(self, controller, cameras, instruction, step_limit, log):
        self.controller, self.cameras, self.log = controller, cameras, log
        self.step, self.step_limit, self.failure = 0, step_limit, None
        self.flange_tcp = controller.T_flange_tcp
        self.refresh()
        self.home = self.proprio['tcp'].copy()
        self.asked_rotation = self.home[:3, :3].copy()
        self.facts = dict(
            instruction=instruction,
            robot='LinkerBot A7 (left) / O6 six-finger hand (left)',
            frame='urdf_base', table_height_m=controller.guard.table_z_m,
            motion_speed_m_s=controller.motion_speed_m_s,
            width_source='nominal O6 percent-stroke estimate; not a physical caliper measurement',
            step_s=1 / 15, physical_success_judge='operator',
            cameras='over_shoulder only; no wrist camera on this rig',
            limits='multi-seed IK preflight per waypoint; 0.3 rad joint-delta cap; '
                   '0.15 m/s safety cap; table floor + workspace box')

    @property
    def over(self):
        return self.failure is not None or self.step >= self.step_limit

    def over_reason(self):
        return self.failure or 'Action budget exhausted; success is judged by the operator'

    def fail(self, reason):
        self.failure = reason

    def refresh(self):
        self.snapshot = self.controller.snapshot()
        opening = opening_from_percent(self.snapshot['percent'])
        stroke = float(self.controller.config['gripper'].get('nominal_stroke_m', 0.10))
        self.proprio = dict(tcp=self.snapshot['tcp'], width=width_from_opening(opening, stroke))
        self.command = opening  # upstream convention: 1 = open, 0 = closed (level = 1 - 2*command)
        return self.proprio

    def reply(self, result=None):
        self.refresh()
        return dict(result=result, proprio=self.proprio, level=1 - 2 * self.command,
                    grip_goal=self.command, log=[])

    @staticmethod
    def binary(value):
        if value is not None and (not np.isfinite(float(value)) or float(value) not in (0., 1.)):
            raise Refused('O6 accepts only fully open/closed commands in this adapter')
        return None if value is None else float(value)

    def _safe_speed(self, speed):
        cap = min(self.controller.motion_speed_m_s,
                  float(self.controller.config.get('max_speed_m_s', MAX_SPEED_M_S)))
        if speed is None:
            return cap
        return min(max(float(speed), MIN_SPEED_M_S), cap)

    def goto(self, pose, grip=None, dry_run=False, speed=None):
        speed = self._safe_speed(speed)
        if not dry_run:
            if not self.controller.allow_motion:
                raise MotionDisabled('Read-only session: arm and gripper commands are disabled')
            if self.failure:
                raise MotionDisabled('Previous motion failed; no further motion in this session')
        target = np.asarray(pose, dtype=float).copy()
        grip = self.binary(grip)
        self.refresh()
        if not dry_run and grip is not None and abs(grip - self.command) > 0.02:
            # O6 has no synchronized grip-during-move primitive; settle the hand first.
            hand = self.controller.gripper(grip)
            self.step += 1
            self.log({'kind': 'linkerbot_grip_before_move', 'opening': grip, **hand})
        res = self.controller.goto(target, speed=speed, dry_run=bool(dry_run))
        if dry_run or not res.get('moved'):
            return self.reply(res)
        self.step += int(res.get('steps', 1))
        self.cameras.invalidate()
        if res.get('reached'):
            self.asked_rotation = target[:3, :3].copy()
        return self.reply(res)

    def call(self, op, **args):
        if op == 'state':
            return self.reply()
        if op == 'goto':
            return self.goto(**args)
        if op == 'gripper':
            opening = self.binary(args['opening'])
            if not self.controller.allow_motion:
                raise MotionDisabled('Read-only session: arm and gripper commands are disabled')
            if self.failure:
                raise MotionDisabled('Previous motion failed; no further motion in this session')
            if self.step + 1 > self.step_limit:
                raise MotionDisabled('Gripper command exceeds remaining action budget')
            t0 = self.controller.clock()
            hand = self.controller.gripper(opening)
            steps = min(max(1, math.ceil((self.controller.clock() - t0) * 15)),
                        self.step_limit - self.step)
            self.step += steps
            self.refresh()
            self.cameras.invalidate()
            goal = 1 - 2 * opening
            return self.reply(dict(moved=True, reached=bool(hand['reached']), blocked=False,
                                   steps=steps, width=self.proprio['width'],
                                   level=1 - 2 * self.command, goal=goal,
                                   holding=hand['holding']))
        if op == 'home':
            out = self.goto(self.home)
            out['result'].update(goal=self.home, home_m=out['result']['err_m'],
                                 home_deg=out['result']['err_deg'])
            return out
        if op == 'wait':
            n = args['n']
            if type(n) is not int or not 1 <= n <= 400 or self.step + n > self.step_limit:
                raise Refused('wait requires 1..400 steps within the remaining budget')
            for _ in range(n):
                if self.controller.stop_request is not None:
                    self.controller.stop_request.check()
                self.controller.sleep(1 / 15)
                self.step += 1
            self.cameras.invalidate()
            return self.reply({'steps': n})
        if op == 'arc':
            return self.arc(**args)
        raise Refused(f'Unknown native operation {op}')

    def arc(self, center, angle, *, axis=(0, 0, 1), grip=None, speed=None, dry_run=False):
        speed = self._safe_speed(speed)
        grip = self.binary(grip)
        angle = float(angle)
        if abs(angle) > 180.0:
            raise Refused('arc allows at most 180 degrees at a time')
        start = self.proprio['tcp'].copy()
        center = np.asarray(center, dtype=float)
        axis = np.asarray(axis, dtype=float)
        axis = axis / np.linalg.norm(axis)
        radius = float(np.linalg.norm(start[:3, 3] - center))
        n = max(1, math.ceil(radius * math.radians(abs(angle)) / 0.02),
                math.ceil(abs(angle) / 5.0))
        if n > 200:
            raise Refused('Arc requires too many waypoints')
        targets = []
        for i in range(1, n + 1):
            rot = Rotation.from_rotvec(axis * math.radians(angle) * i / n).as_matrix()
            target = start.copy()
            target[:3, :3] = rot @ start[:3, :3]
            target[:3, 3] = center + rot @ (start[:3, 3] - center)
            targets.append(target)
        if dry_run:
            reach = self.controller.preflight_path(targets)
            res = dict(moved=False, reached=bool(reach['ok']), blocked=False, steps=0,
                       err_m=0., err_deg=0., reach=reach, end=targets[-1])
            return self.reply(res)
        if not self.controller.allow_motion:
            raise MotionDisabled('Read-only session: arm and gripper commands are disabled')
        before = self.step
        out = None
        for i, target in enumerate(targets):
            out = self.goto(target, grip=grip if i == 0 else None, speed=speed)
            if not out['result'].get('reached'):
                break
        out['result'].update(end=targets[-1], steps=self.step - before)
        return out


class LinkerBotHost(ArmHost):
    backend_type = LinkerBotBackend
    public = CALLS
    cams = ('over_shoulder',)
    aliases = {'head': 'over_shoulder', 'external': 'over_shoulder',
               'front': 'over_shoulder', 'agentview': 'over_shoulder'}
    step_s = 1 / 15

    def __init__(self, controller, cameras, instruction, *, step_limit=600,
                 attach=lambda *a: None, log=lambda e: None, record_state=lambda e: None,
                 sam3_url=''):
        self.controller, self.cameras, self.record_state = controller, cameras, record_state
        self.finger_stroke_m = float(controller.config['gripper'].get('nominal_stroke_m', 0.10))
        self.backend = self.backend_type(controller, cameras, instruction, step_limit, log)
        cameras.refresh(self.cams)
        scene = DepthScene(sam3_url, cams=list(self.cams), check_cam=cameras.name,
                           log=log) if sam3_url else None
        opened = dict(facts=self.backend.facts, start=self.backend.proprio,
                      level=1 - 2 * self.backend.command)
        super().__init__(self.backend, opened, scene=scene, attach=attach, log=log)
        self.camera_names = list(self.cams)
        if self.backend.command <= 0.02:
            self.holding = self._width() > HOLD_MIN_M
            self.held_width = self.grasp_width = self._width() if self.holding else None

    @property
    def step(self):
        return self.backend.step

    @property
    def over(self):
        return self.backend.over

    def dispatch(self, name, args, kwargs):
        try:
            if name in MOTIONS or name == 'state':
                self._call('state')
            result = super().dispatch(name, args, kwargs)
            if (name in MOTIONS and not kwargs.get('dry_run')) or name in ('state', 'wait'):
                self._record()
            return result
        except GuardRefused as exc:
            raise CallFailed('NotExecuted', 'Move NOT executed: ' + str(exc) +
                             '; no arm/gripper command sent for this call. Revise the proposed path.') from exc
        except MotionDisabled as exc:
            raise CallFailed('NotExecuted', str(exc)) from exc
        except (RuntimeError, TimeoutError) as exc:
            raise CallFailed('RobotError', str(exc)) from exc
        except ValueError as exc:
            raise CallFailed('ValueError', str(exc)) from exc

    def _goto(self, xyz=None, *, by=None, pitch=None, yaw=None, roll=None, grip=None,
              speed=None, dry_run=False):
        v = speed_of(speed)
        if any(a is not None for a in (pitch, yaw, roll)):
            return super()._goto(xyz, by=by, pitch=pitch, yaw=yaw, roll=roll, grip=grip,
                                 speed=speed, dry_run=dry_run)
        # Keep the exact last requested matrix; display angles fold yaw/roll near vertical.
        tcp = self._tcp().copy()
        p = tcp[:3, 3].copy() if xyz is None else point_of(xyz)
        if by is not None:
            p = p + vector_of(by, 'by')
        pose = tcp.copy()
        pose[:3, 3] = p
        pose[:3, :3] = self.backend.asked_rotation.copy()
        opening = None if grip is None else opening_of(grip)
        res = self._call('goto', pose=pose, grip=opening, dry_run=bool(dry_run), speed=v)['result']
        move = self._move(res, p, self.asked, bool(dry_run), rot=pose[:3, :3])
        self.log({'kind': 'goto', 'target': p, 'target_rotation': pose[:3, :3],
                  'speed': self.backend._safe_speed(v), 'grip': opening,
                  'dry_run': bool(dry_run), 'result': brief(res)})
        if res.get('moved') and opening is not None:
            self._grip_asked(opening, tcp)
        if not res.get('moved') and not dry_run:
            raise CallFailed('NotExecuted', str(move))
        return move

    def _record(self):
        s = self.backend.snapshot
        self.record_state(dict(
            T_base_tcp=self.proprio['tcp'].tolist(),
            T_base_flange=s['T_base_flange'].tolist(),
            T_flange_tcp=self.backend.flange_tcp.tolist(),
            joints_rad=list(s['q']), gripper_percent=list(s['percent']),
            read_only=not self.controller.allow_motion,
            width_calibrated=False, tcp_calibrated=False))

    def state(self):
        self._call('state')
        self._slipped(False)
        self._record()
        return super()._state()

    def _state(self):
        self._slipped(False)
        return super()._state()

    def task(self):
        return dict(self.facts, read_only=not self.controller.allow_motion,
                    table_guard=self.controller.guard.describe())

    def views(self, cams=None):
        return self.cameras.cached(list(self.cams) if cams is None else cams)

    def _look(self, cams='all', **kwargs):
        names = list(self.cams) if cams in ('all', None) else [cams] if isinstance(cams, str) else list(cams)
        self.cameras.refresh(names, step=self.step)
        return super()._look(cams, **kwargs)

    def _image(self, cam):
        self.cameras.refresh([self.check_cam(cam)], step=self.step)
        return super()._image(cam)

    def _grip_asked(self, opening, start):
        if opening == self.grip_goal and opening == 0. and self.holding:
            return  # repeated close preserves the existing hold/slip history
        super()._grip_asked(opening, start)
        if opening == 0.:
            self.holding = self._width() > HOLD_MIN_M
            self.held_width = self.grasp_width = self._width() if self.holding else None
            if self.scene is not None and self.holding:
                self.scene.grasped(self._tcp())

    def _gripper(self, opening):
        if opening_of(opening) == 0. and self.grip_goal == 0. and self.holding:
            res = self._call('gripper', opening=0.)['result']
            notes = self._slipped()
            result = R.Grip(opening=0., width_m=round(self._width(), 4), holding=self.holding,
                            goal=0., steps=res['steps'], steps_left=self._left(), notes=notes)
        else:
            result = super()._gripper(opening)
        result.notes.append('width_m is a nominal O6 percent-stroke estimate, not physically '
                            'calibrated; holding is a heuristic — confirm with robot.look')
        return result