"""RuaHarness episode integration and the LinkerBot A7+O6 command line.

Read-only by default; --allow-motion plus a validated calibration_review is
required for any arm/hand command. q / Ctrl+C stops via the upstream operator
stop (reused unmodified from real/franka/operator_stop.py).
"""
from __future__ import annotations

import argparse
import copy
import json
from contextlib import nullcontext
from pathlib import Path

from ...runtime.session import Session
from . import _workspace
from .cameras import OrbbecCameras
from .controller import A7O6Controller, MotionDisabled
from .host import LinkerBotHost


class LinkerBotSession(Session):
    bench = 'linkerbot_a7'
    proxy = 'rua_harness.real.linkerbot_a7.proxy'
    deadline_budgets = 1

    def __init__(self, config, instruction, *, name='inspect', allow_motion=False,
                 step_limit=600, controller_factory=None, cameras_factory=None):
        super().__init__({'task_name': name})
        self.config, self._instruction = config, instruction
        self.allow_motion, self._step_limit = allow_motion, step_limit
        self.controller_factory = controller_factory or A7O6Controller
        self.cameras_factory = cameras_factory or OrbbecCameras
        self.controller = self.cameras = self.host = self.rec = None
        self._lock = None
        self.stop_request = None
        self.operator_stop = None

    def record_name(self):
        return f'linkerbot_a7-{self.info["task_name"]}'

    def prompt_folder(self):
        return 'linkerbot_a7'

    def open(self, settings, rec, attach):
        self.rec = rec
        review = self.config.get('calibration_review', {})
        if self.allow_motion and review.get('status') != 'validated':
            raise MotionDisabled(
                'Camera/TCP calibration requires Stage A validation before motion: '
                + str(review.get('reason', '')))
        root = _workspace.find_workspace_root(self.config.get('workspace_root'))
        lock_path = Path.home() / '.local/state/rua_harness/linkerbot_a7.lock'
        self._lock = _workspace.process_lock(lock_path)
        self._lock.__enter__()
        try:
            with self.stop_request.defer() if self.stop_request is not None else nullcontext():
                self.controller = self.controller_factory(
                    self.config, allow_motion=self.allow_motion, log=rec.event)
                self.controller.stop_request = self.stop_request
                self.controller.open_readonly()
            with self.stop_request.defer() if self.stop_request is not None else nullcontext():
                self.cameras = self.cameras_factory(self.config, log=rec.event)
                self.cameras.open()
            self.host = LinkerBotHost(
                self.controller, self.cameras, self.instruction,
                step_limit=self.step_limit, attach=attach, log=rec.event,
                record_state=rec.state, sam3_url=settings.sam3_url)
        except BaseException:
            self.close()
            raise

    def close(self):
        try:
            if self.host is not None and self.host.scene is not None:
                self.host.scene.close()
            if self.cameras is not None:
                self.cameras.close()
        finally:
            try:
                if self.controller is not None:
                    if self.rec is not None:
                        self.controller.write_audit(self.rec.dir / 'controller-audit.json')
                    self.controller.close()
            finally:
                if self._lock is not None:
                    self._lock.__exit__(None, None, None)
                    self._lock = None

    def conclude(self, timeout_s):
        return self.verdict

    @property
    def step(self):
        return 0 if self.host is None else self.host.step

    @property
    def step_limit(self):
        return self._step_limit

    @property
    def instruction(self):
        return self._instruction

    @property
    def over(self):
        return self.host is not None and self.host.over

    @property
    def verdict(self):
        return {'success': None, 'step': self.step, 'step_limit': self.step_limit}

    def dispatch(self, name, args, kwargs):
        if self.stop_request is not None:
            self.stop_request.check()
        return self.host.dispatch(name, args, kwargs)

    def card(self, settings):
        return ('# LinkerBot A7 + O6 task card\n\n' + self.instruction + '\n\n'
                + json.dumps(self.host.task(), indent=2) + '\n\nInitial measured state:\n'
                + str(self.host.state())
                + '\nInitial images: over_shoulder only (no wrist camera). RGB-D 640x360.'
                + '\nPhysical success is judged by the operator; q / Ctrl+C stops the session.',
                {'task': self.info['task_name'], 'read_only': not self.allow_motion})

    def start_pictures(self):
        return [(n, v.image) for n, v in self.cameras.cache.items()]

    def frames(self):
        return {n: v.image for n, v in self.host.views(self.host.camera_names).items()}

    def tools(self):
        tools = copy.deepcopy(super().tools())
        finish = next(t['function'] for t in tools if t['function']['name'] == 'finish')
        finish['parameters']['properties']['status']['enum'].append('done')
        finish['description'] = ('End the session and report observed results; '
                                 'no automatic physical success judge.')
        return tools

    def report(self, finish):
        return {'agent_report': finish, 'success': None, 'evaluation': {'source': 'none'},
                'operator_stop': self.operator_stop, 'read_only': not self.allow_motion}

    def over_text(self):
        return 'Session action budget exhausted; no automatic result evaluation.'

    def timing_note(self):
        return ('The real world does not pause. Read-only sessions never command arm or '
                'hand motion.')

    def finished_text(self):
        return ('Session finished. The robot receives no automatic home, stop or gripper '
                'command; a loaded hand is never auto-released.')


def main(argv=None):
    from ...runtime.episode import Episode, Settings

    root = Path(__file__).resolve().parents[4]  # harness/
    ap = argparse.ArgumentParser(
        description='LinkerBot left A7 + O6 backend; read-only by default')
    ap.add_argument('--robot-config', type=Path,
                    default=root / 'config/linkerbot_a7.local.json')
    ap.add_argument('--config', type=Path,
                    help='RuaHarness model settings JSON; key stays in private file/environment')
    ap.add_argument('--task',
                    default='Inspect the camera and the robot state without moving anything.')
    ap.add_argument('--name', default='inspect')
    ap.add_argument('--script', type=Path,
                    help='Scripted cells; no model key or network model call needed')
    ap.add_argument('--check', action='store_true',
                    help='Run the Stage A read-only calibration check script')
    ap.add_argument('--results', type=Path, default=root / 'results')
    ap.add_argument('--step-limit', type=int, default=600)
    ap.add_argument('--manual-stop', action='store_true',
                    help='q / Ctrl+C: stop this task and save its records')
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--read-only', action='store_true',
                      help='Explicit default; arm and hand writes refused')
    mode.add_argument('--allow-motion', action='store_true',
                      help='Enable controller writes for an authorized staged experiment')
    args = ap.parse_args(argv)
    if args.step_limit < 1:
        ap.error('--step-limit must be positive')
    if args.check and (args.allow_motion or args.script):
        ap.error('--check cannot be combined with --allow-motion or --script')
    robot_config = json.loads(args.robot_config.read_text(encoding='utf-8'))
    config = json.loads(args.config.read_text(encoding='utf-8')) if args.config else {}
    check_script = Path(__file__).resolve().parent / 'check_script.py'
    if args.check:
        config['script'] = str(check_script)
    elif args.script:
        config['script'] = str(args.script.resolve())
    settings = Settings.from_config(config)
    if args.check:
        settings.script = str(check_script)
    if not settings.script:
        if settings.api_base == 'https://api.example.com/v1':
            ap.error('Model endpoint is not configured. Use --check, --script or --config.')
        settings.api_key()
    session = LinkerBotSession(robot_config, args.task, name=args.name,
                               allow_motion=args.allow_motion, step_limit=args.step_limit)
    if args.manual_stop:
        from ..franka.operator_stop import OperatorEpisode
        episode = OperatorEpisode(session, settings, args.results)
    else:
        episode = Episode(session, settings, args.results)
    episode.run()
    print(episode.rec.dir)
    failed_cell = False
    cells = episode.rec.dir / 'cells.jsonl'
    if cells.exists():
        failed_cell = any(json.loads(line).get('error')
                          for line in cells.read_text(encoding='utf-8').splitlines())
    if episode.end == 'operator_stop':
        return 2 if (session.operator_stop is None or
                     session.operator_stop['arm'].get('confirmed') is False or
                     episode.errors) else 130
    return int(episode.end in ('error', 'gateway_error') or bool(failed_cell))