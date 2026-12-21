"""Offline checks of candidate ordering, pregrasp cache and worker isolation."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, redirect_stdout
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import grasp_cli
import grasp_ik
import ik_parallel


class OfflineModel:
    """A seed-dependent model that supports only the mathematical SDK methods."""

    def set_joint_limits(self, limits):
        self.limits = limits

    def get_joint_limits(self):
        return [(-1.0, 1.0)] * 7

    def inverse_kinematics(self, target, *, current_angles):
        self.expected = target
        return [q + 0.01 for q in current_angles]

    def forward_kinematics(self, _):
        return self.expected


class OfflinePose:
    @staticmethod
    def from_list(values):
        return SimpleNamespace(**dict(zip(("x", "y", "z", "rx", "ry", "rz"), values)))


def _offline_init(side, tcp, startup=None):
    if side != "left" or tuple(tcp) != (0.0, 0.0, 0.0):
        raise ValueError("Worker did not receive the requested calibration")
    ik_parallel._worker_model = (OfflineModel(), OfflinePose)
    if startup is not None:
        startup.wait(timeout=10)


def _offline_pool(**kwargs):
    # Keep the real spawn context, queue and result serialization.
    return ProcessPoolExecutor(**dict(kwargs, initializer=_offline_init))


@contextmanager
def _inline_pool(**kwargs):
    _offline_init(*kwargs["initargs"][:2])
    try:
        yield SimpleNamespace(map=map)
    finally:
        ik_parallel._worker_model = None


class ParallelIKTests(unittest.TestCase):
    def setUp(self):
        self.args = grasp_cli.parse_args(["--static-scene", "--candidate-limit", "0"], "test")
        self.args.ik_workers = 2
        self.args.ik_batch_size = 4
        self.library = json.loads(self.args.library.read_text(encoding="utf-8"))
        self.library["candidates"] = self.library["candidates"][:6]
        self.obj = json.loads(self.args.object.read_text(encoding="utf-8"))

    def plan(self):
        return grasp_ik.plan_library_grasp(
            self.args,
            OfflineModel(),
            OfflinePose,
            [0.0] * 7,
            [(-1.0, 1.0)] * 7,
            np.eye(4),
            self.library,
            self.obj,
        )[:2]

    def test_spawn_order_cache_replay_and_reuse(self):
        self.args.ik_early_stop = False
        self.args.ik_workers = 0
        self.args.ik_audit = []
        baseline, _ = self.plan()
        trace = self.args.ik_audit
        self.args.ik_workers = 2
        with patch.object(ik_parallel, "ProcessPoolExecutor", side_effect=_offline_pool) as build:
            with ik_parallel.session(self.args):
                for _ in range(2):
                    self.args.ik_audit = []
                    row, stats = self.plan()
                    self.assertEqual(len(self.args.ik_audit), 6)
                    self.assertEqual(trace, self.args.ik_audit)
                    self.assertEqual(row[1]["candidate_id"], baseline[1]["candidate_id"])
                    np.testing.assert_allclose(row[8:11], baseline[8:11], atol=1e-12)
                    self.assertGreater(stats["seed_replays"], 0)
                    self.assertEqual(stats["speculative_pregrasps"], 6)
                build.assert_called_once()
        self.assertIsNone(ik_parallel._active.get())

    def test_initial_shortlist_finishes_before_any_parallel_work(self):
        self.args.candidate_limit = 1
        with (
            patch.object(ik_parallel, "ProcessPoolExecutor", _inline_pool),
            ik_parallel.session(self.args),
        ):
            _, stats = self.plan()
        self.assertEqual(stats["tested"], 1)
        self.assertEqual(stats["speculative_pregrasps"], 0)

    def test_parallel_tail_starts_after_serial_failure_and_consumes_one(self):
        self.args.candidate_limit = 1
        with (
            patch.object(ik_parallel, "ProcessPoolExecutor", _inline_pool),
            ik_parallel.session(self.args),
        ):
            original = ik_parallel.goto._solve_ik
            first = True

            def reject_first(*args):
                nonlocal first
                if first:
                    first = False
                    return None
                return original(*args)

            with patch.object(ik_parallel.goto, "_solve_ik", side_effect=reject_first):
                _, stats = self.plan()
        self.assertEqual(stats["tested"], 2)
        self.assertEqual(stats["speculative_pregrasps"], 4)
        self.assertEqual(stats["pregrasp_ik_fail"], 1)

    def test_worker_fallback_uses_current_after_failed_cached_seed(self):
        job = ik_parallel.Job((0,) * 6, (0.2,) * 7, (0,) * 7, ((-1, 1),) * 7)
        with (
            patch.object(ik_parallel, "_worker_model", (OfflineModel(), OfflinePose)),
            patch.object(ik_parallel.goto, "_solve_ik", side_effect=[None, "solved"]) as solver,
        ):
            self.assertEqual(ik_parallel._solve(job), ("solved", True))
            self.assertEqual(solver.call_args_list[0].args[2], list(job.seed))
            self.assertEqual(solver.call_args_list[1].args[2], list(job.current))

    def test_no_hardware_or_workers_for_speed_only_and_serial(self):
        with patch.object(ik_parallel, "ProcessPoolExecutor") as pool:
            for workers, measure in [(2, True), (0, False), (1, False)]:
                self.args.ik_workers, self.args.measure_conveyor_speed = workers, measure
                with ik_parallel.session(self.args):
                    self.assertIsNone(ik_parallel._active.get())
            pool.assert_not_called()

    def test_changed_tcp_rejected_and_session_closed(self):
        with self.assertRaisesRegex(RuntimeError, "matching"):
            with (
                patch.object(ik_parallel, "ProcessPoolExecutor", _inline_pool),
                ik_parallel.session(self.args),
            ):
                self.args.tcp = (0, 0, 0.01)
                self.plan()
        self.assertIsNone(ik_parallel._active.get())

    def test_ab_detects_seed_or_winner_differences(self):
        sample = (0.0, [0.0] * 7, 0.0, 0.0, 0)
        a = dict(trace=[("a", sample, False)], winner="a", joints=[[0.0] * 7] * 3)
        self.assertEqual(ik_parallel._compare(a, a), [])
        self.assertEqual(ik_parallel._compare(a, dict(a, winner="b")), ["final selection"])
        b = dict(a, trace=[("a", (*sample[:4], 2), False)])
        self.assertEqual(ik_parallel._compare(a, b), ["a"])
        self.assertEqual(ik_parallel._compare(a, dict(a, joints=[[0.0] * 7])), ["final selection"])
        self.assertEqual(
            ik_parallel._compare(dict(a, score=2.0), dict(a, score=1.0)), ["final selection"]
        )
        checked = dict(a, stages=[("a:grasp", sample), ("a:lift", sample)])
        rejected = dict(a, stages=[("a:grasp", sample), ("a:lift", None)])
        self.assertEqual(ik_parallel._compare(checked, rejected), ["a:lift"])
        self.assertEqual(ik_parallel._compare(checked, a), ["grasp/lift count"])
        invalid = dict(a, stages=[("a:grasp", (float("inf"), *sample[1:]))])
        self.assertEqual(ik_parallel._compare(invalid, invalid), ["a:grasp"])

    def test_ab_entry_uses_actual_planner_without_device_access(self):
        with (
            patch.object(sys, "argv", ["ik_parallel.py", "--workers", "2", "--limit", "6"]),
            patch.object(ik_parallel, "_kinematics", return_value=(OfflineModel(), OfflinePose)),
            patch.object(ik_parallel, "ProcessPoolExecutor", _inline_pool),
            redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(ik_parallel.main(), 0)
        self.assertIn('"same": true', output.getvalue())
        self.assertIn('"pregrasp_solved": 6', output.getvalue())
        self.assertIn('"grasp_solved": 6', output.getvalue())
        self.assertIn('"lift_solved": 6', output.getvalue())

    def test_invalid_size_fails_before_spawning(self):
        with patch.object(ik_parallel, "ProcessPoolExecutor") as pool:
            for workers, size in [(-1, 4), (2, 0), (33, 8), (2, 129)]:
                self.args.ik_workers, self.args.ik_batch_size = workers, size
                with self.assertRaises(ValueError):
                    with ik_parallel.session(self.args):
                        self.fail("invalid pool configuration accepted")
            pool.assert_not_called()
