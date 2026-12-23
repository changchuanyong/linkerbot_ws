"""Ordered pregrasp IK on reusable, hardware-free A7 kinematics workers."""

import runlog
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from multiprocessing import get_context

import goto_pose as goto


_active = ContextVar("pregrasp_pool", default=None)
_worker_model = None


def _kinematics(side, tcp):
    from workspace_sdk import use_sdk

    use_sdk("arm")
    from linkerbot_arm import Pose
    from linkerbot_arm.arm.kinetix import ArmKinetix

    return ArmKinetix.from_builtin("a7", side, tcp_offset=list(tcp), world_frame="urdf"), Pose


def _initialize(side, tcp, startup):
    global _worker_model
    _worker_model = _kinematics(side, tcp)
    # One fast worker can consume every readiness task before the rest finish
    # importing Pinocchio. Require all models to be ready before observing.
    startup.wait(timeout=90)


def _ready(_):
    if _worker_model is None:
        raise RuntimeError("IK worker did not initialize")


@dataclass(frozen=True)
class Job:
    pose: tuple
    seed: tuple
    current: tuple
    limits: tuple


def _solve(job):
    arm, pose = _worker_model
    arm.set_joint_limits(list(job.limits))
    target = pose.from_list(list(job.pose))
    return solve_pregrasp(arm, target, list(job.seed), list(job.current), job.limits)


def solve_pregrasp(arm, target, seed, current, limits):
    """Use the same multi-start and fallback sequence on either execution path."""
    solution = goto._solve_ik(arm, target, seed, seed, limits)
    retried = solution is None and tuple(seed) != tuple(current)
    if retried:
        solution = goto._solve_ik(arm, target, current, current, limits)
    return solution, retried


def _config(args):
    return args.side, tuple(float(x) for x in args.tcp), int(args.ik_workers)


def _settings(args):
    workers = int(getattr(args, "ik_workers", 0))
    size = int(getattr(args, "ik_batch_size", 8))
    if not 0 <= workers <= 32 or not 1 <= size <= 128:
        raise ValueError("Invalid IK worker or batch size")
    return workers, size


@contextmanager
def session(args):
    """Initialize before observing, reuse across yaw probes and replanning, close on exit."""
    workers, _ = _settings(args)
    if workers <= 1 or getattr(args, "measure_conveyor_speed", False):
        yield
        return
    config = _config(args)
    side, tcp, _ = config
    ctx = get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=_initialize,
        initargs=(side, tcp, ctx.Barrier(workers)),
    ) as executor:
        # Force initialization before starting camera acquisition and robot staging.
        list(executor.map(_ready, range(workers)))
        token = _active.set((config, executor))
        try:
            yield
        finally:
            _active.reset(token)


def ordered_pregrasps(args, candidates, serial_count, prepare, seed_for, solve, current, limits, stats):
    """Yield candidates in serial order, rechecking seeds after each cache update.

    Only the immutable pose/seed/limits are sent to workers. A speculative result
    cannot be consumed if a preceding candidate changed its nearest cached seed.
    """
    workers, size = _settings(args)
    parallel = workers > 1 and len(candidates) > serial_count
    if parallel:
        active = _active.get()
        if active is None or active[0] != _config(args):
            raise RuntimeError("Parallel IK requires a matching ik_parallel.session(args)")
        executor = active[1]
        bounds = tuple(tuple(map(float, pair)) for pair in limits)
        origin = tuple(map(float, current))
    stats.update(ik_workers=workers, speculative_pregrasps=0, seed_replays=0)
    offset = 0
    while offset < len(candidates):
        if not parallel or offset < serial_count:
            record = prepare(candidates[offset])
            result = solve(record, seed_for(record))
            offset += 1
            yield record, result
            continue

        batch = [prepare(c) for c in candidates[offset : offset + size]]
        jobs = [Job(tuple(r["pre_zyx"]), tuple(seed_for(r)), origin, bounds) for r in batch]
        stats["speculative_pregrasps"] += len(jobs)
        # Consume in priority order even when process completion order differs.
        results = executor.map(_solve, jobs)
        for record, job, result in zip(batch, jobs, results, strict=True):
            seed = seed_for(record)
            if tuple(seed) != job.seed:
                stats["seed_replays"] += 1
                result = solve(record, seed)
            yield record, result
        offset += len(batch)


def _compare(first, second):
    """Require identical IDs, fallback and seed index, plus matching joints and residuals."""
    import numpy as np

    def equal(left, right):
        if left is None or right is None:
            return left is right
        left, right = np.asarray(left), np.asarray(right)
        return (
            left.shape == right.shape
            and np.isfinite(left).all()
            and np.isfinite(right).all()
            and np.allclose(left, right, rtol=0, atol=1e-8)
        )

    def same_solution(x, y):
        if x is None or y is None:
            return x is y
        return x[4] == y[4] and equal(x[1], y[1]) and equal([x[0], *x[2:4]], [y[0], *y[2:4]])

    a, b = first["trace"], second["trace"]
    if len(a) != len(b):
        return ["candidate count"]
    errors = []
    for (name, x, retry), (other, y, retry2) in zip(a, b):
        if name != other or retry != retry2 or not same_solution(x, y):
            errors.append(name)
    a, b = first.get("stages", []), second.get("stages", [])
    if len(a) != len(b):
        errors.append("grasp/lift count")
    for (name, x), (other, y) in zip(a, b):
        if name != other or not same_solution(x, y):
            errors.append(name)
    if (
        first["winner"] != second["winner"]
        or not equal(first["joints"], second["joints"])
        or not equal(first.get("score"), second.get("score"))
    ):
        errors.append("final selection")
    return errors


def main():
    """Run the actual static planner twice using Pinocchio only, without ROS or CAN."""
    import argparse
    import json
    from pathlib import Path
    from time import perf_counter
    import numpy as np
    import grasp_cli
    import grasp_ik

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--object-pose", type=Path, help="JSON 4x4 T_base_object, in metres")
    parser.add_argument("--seed", type=float, nargs=7, default=[0.0] * 7)
    parser.add_argument("--out", type=Path)
    options = parser.parse_args()
    if not 2 <= options.workers <= 32 or not 1 <= options.batch_size <= 128 or options.limit < 0:
        parser.error("workers must be 2..32, batch size 1..128 and limit >= 0")
    args = grasp_cli.parse_args(
        ["--static-scene", "--ik-search-all", "--candidate-limit", "0"], "IK A/B"
    )
    library = json.loads(args.library.read_text(encoding="utf-8"))
    if options.limit:
        library["candidates"] = library["candidates"][: options.limit]
    obj = json.loads(args.object.read_text(encoding="utf-8"))
    pose = np.eye(4)
    pose[:3, 3] = [0.38, 0.10, 0.01]
    if options.object_pose:
        pose = np.array(json.loads(options.object_pose.read_text(encoding="utf-8")), dtype=float)
    if pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.isfinite(options.seed).all():
        parser.error("expected a finite 4x4 transform and finite seed")
    if (
        not np.allclose(pose[3], [0, 0, 0, 1])
        or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-6)
        or np.linalg.det(pose[:3, :3]) < 0
    ):
        parser.error("--object-pose must contain a rigid transform")
    model, Pose = _kinematics(args.side, args.tcp)
    limits = model.get_joint_limits()
    args.ik_batch_size = options.batch_size
    args.ik_shortlist_size = len(library["candidates"])

    def measure(workers):
        args.ik_workers = workers
        args.ik_audit = []
        args.ik_stage_audit = []
        start = perf_counter()
        with session(args):
            ready = perf_counter()
            try:
                row, _, _, _ = grasp_ik.plan_library_grasp(
                    args, model, Pose, options.seed, limits, pose, library, obj
                )
            except RuntimeError as exc:
                if "搜索过的 library 候选均未通过" not in str(exc):
                    raise
                row = None
            elapsed = perf_counter() - ready
        return {
            "trace": args.ik_audit,
            "stages": args.ik_stage_audit,
            "score": float(row[0]) if row is not None else None,
            "winner": row[1]["candidate_id"] if row is not None else None,
            "joints": np.array(row[8:11]).tolist() if row is not None else None,
            "planning_s": elapsed,
            "startup_s": ready - start,
        }

    serial = measure(0)
    parallel = measure(options.workers)
    mismatches = _compare(serial, parallel)
    if len(serial["trace"]) != len(library["candidates"]):
        mismatches.append("incomplete search")
    summary = {
        "same": not mismatches,
        "mismatches": mismatches,
        "candidates": len(serial["trace"]),
        "pregrasp_solved": sum(result is not None for _, result, _ in serial["trace"]),
        "grasp_solved": sum(
            tag.endswith(":grasp") and result is not None for tag, result in serial["stages"]
        ),
        "lift_solved": sum(
            tag.endswith(":lift") and result is not None for tag, result in serial["stages"]
        ),
        "planning_speedup": serial["planning_s"] / parallel["planning_s"],
        "workers": options.workers,
        "batch_size": options.batch_size,
        "pose": pose.tolist(),
        "seed": options.seed,
        "serial": {k: v for k, v in serial.items() if k not in ("trace", "stages")},
        "parallel": {k: v for k, v in parallel.items() if k not in ("trace", "stages")},
    }
    result = json.dumps(summary, allow_nan=False, indent=2)
    print(result)
    if options.out:
        options.out.write_text(result + "\n", encoding="utf-8")
    return int(bool(mismatches))


if __name__ == "__main__":
    with runlog.session('ik_parallel'):
        # Keep the active session in the same module imported by grasp_ik.
        import ik_parallel

        raise SystemExit(ik_parallel.main())
