#!/usr/bin/env python3
"""Offline A7/O6 batch IK, static collision screening and GB10 benchmarks."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from curobo_offline.batch_inputs import BatchInput
from curobo_offline.batch_search import Search
from curobo_offline.batch_solver import GpuBatch, SdkBatch


def latency(samples):
    return dict(p50_ms=float(np.median(samples)), p95_ms=float(np.percentile(samples, 95)), samples_ms=samples)


def sweep(options, data, search):
    report = []
    source = data.targets[0]
    solver = search.solver
    torch = solver.torch if options.backend == "curobo" else None
    for n in options.sizes:
        if torch is not None:
            solver.solvers.clear()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        count = len(source)
        indices = np.arange(n)*count//n if n < count else np.arange(n) % count
        matrices = source[indices]
        primary = np.tile(data.seed, (n, 1))
        samples = []
        for _ in range(options.warmup+options.repeat):
            start = perf_counter()
            joints, accepted = solver.solve(matrices, primary)
            samples.append((perf_counter()-start)*1000)
        timing = latency(samples[options.warmup:])
        hits = accepted.any(1)
        result = dict(batch=n, hits=int(hits.sum()), unique_targets=int(np.unique(indices).size),
                      unique_hits=int(np.unique(indices[hits]).size), first_ms=samples[0],
                      candidates_per_s=1000*n/timing["p50_ms"], **timing)
        if torch is not None:
            result.update(peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                          peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        if search.geometry is not None:
            # Time one configuration per input, using the seed where IK found
            # no solution. This isolates static collision cost from IK cost.
            q = np.where(hits[:, None], joints[np.arange(n), accepted.argmax(1)], primary)
            collision = []
            for _ in range(options.warmup+options.repeat):
                start = perf_counter()
                gap = search.geometry.clearance(q, "pre")
                collision.append((perf_counter()-start)*1000)
            result["static_collision"] = dict(latency(collision[options.warmup:]), clear=int(np.count_nonzero(gap >= 0)))
        report.append(result)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--backend", choices=("curobo", "sdk"), default="curobo")
    parser.add_argument("--sdk-python", type=Path, help="SDK venv Python when using --backend sdk")
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--sdk-workers", type=int, default=8)
    parser.add_argument("--collision", choices=("mesh", "none"), default="mesh")
    parser.add_argument("--mode", choices=("search", "original", "sweep"), default="search")
    parser.add_argument("--sizes", type=int, nargs="+", default=[256,512,659,1024,2048,4096,8192,16384])
    parser.add_argument("--distances", type=float, nargs="+", default=[.08, .14, .20])
    parser.add_argument("--azimuths", type=float, nargs="+", default=[-30., 0., 30., 60., 90.])
    parser.add_argument("--rolls", type=float, nargs="+", default=[-12., 0., 12.])
    parser.add_argument("--all-anchors", action="store_true", help="sample all original candidates without contact-IK culling")
    parser.add_argument("--fine-parents", type=int, default=8)
    parser.add_argument("--fine-step", type=int, default=1, help="keep every Nth fine sample")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    args = parser.parse_args(argv)
    if not (1 <= args.seeds <= 128 and 1 <= args.sdk_workers <= 32 and args.repeat >= 1 and args.warmup >= 0
            and args.fine_parents >= 0 and args.fine_step >= 1 and all(n >= 1 for n in args.sizes)
            and np.isfinite(args.distances+args.azimuths+args.rolls).all() and min(args.distances) > 0):
        parser.error("invalid seed count, worker count or sampling/timing parameters")
    if args.backend == "sdk" and args.collision == "mesh" and args.sdk_python is None:
        parser.error("SDK IK with GPU mesh screening requires --sdk-python")
    data = BatchInput.read(args.input)
    root = args.repo_root.resolve()
    geometry = None
    if args.collision == "mesh":
        from curobo_offline.batch_geometry import BatchGeometry
        geometry = BatchGeometry(root, data)
    solver = (GpuBatch(root, data, args.seeds) if args.backend == "curobo"
              else SdkBatch(root, data, args.seeds, args.sdk_workers, args.sdk_python))
    try:
        search = Search(data, solver, geometry)
        if args.mode == "sweep":
            result = sweep(args, data, search)
            measured = None
        else:
            times = []
            for _ in range(args.warmup+args.repeat):
                start = perf_counter()
                result = search.original() if args.mode == "original" else search.search(
                    args.distances, args.azimuths, args.rolls, args.fine_parents, args.fine_step, args.all_anchors)
                times.append((perf_counter()-start)*1000)
            measured = latency(times[args.warmup:])
        report = dict(schema="a7-curobo-batch/v1", backend=args.backend, seeds=args.seeds, side=data.side,
                      mode=args.mode, inputs=len(data.ids), collision_checked=geometry is not None,
                      collision_scope="static_endpoints" if geometry else None, timing=measured, result=result)
        if geometry is not None:
            report["collision_model"] = dict(spheres=geometry.sphere_count, pipe_parts=geometry.mesh.parts,
                                              pipe_faces=geometry.mesh.faces, belt_center_m=data.belt_center.tolist())
        output = json.dumps(report, indent=2, allow_nan=False)
        if args.out:
            args.out.write_text(output+"\n", encoding="utf-8")
        else:
            print(output)
    finally:
        solver.close()


if __name__ == "__main__":
    main()
