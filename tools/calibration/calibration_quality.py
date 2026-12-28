"""Offline A7 ChArUco analysis and independent physical acceptance."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import time
from pathlib import Path
import sys

# Direct invocation also needs the shared tools (runlog, SDK and camera).
TOOLS = str(Path(__file__).resolve().parents[1])
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from calibration import calibrate_eye_to_hand as cal
from calibration import calibration_acceptance as acceptance
from calibration.charuco_refinement import pixel_rms


def write(path, data):
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text + "\n")


def compare(samples, held):
    results = {}
    for mode in ("raw", "equal", "median"):
        try:
            X, Y, solver, metrics, _ = cal.solve_eye_to_hand(cv2, samples, weighting=mode)
            results[mode] = dict(solver=solver, global_reprojection=metrics["global_reprojection"],
                                 fit_raw_rms_px=pixel_rms(cv2, samples, X, Y),
                                 check_raw_rms_px=pixel_rms(cv2, held, X, Y),
                                 **acceptance.closure(X, Y, held))
        except (ValueError, RuntimeError, np.linalg.LinAlgError, cv2.error) as exc:
            results[mode] = {"error": str(exc)}
    return results


def summarize(rows):
    ok = [row for row in rows if "error" not in row]
    summary = dict(attempted=len(rows), successful=len(ok), failed=len(rows)-len(ok))
    if len(ok) < 2:
        return summary
    for key in ("translation_mm", "rotation_deg", "max_workspace_shift_mm"):
        values = np.array([r[key] for r in ok])
        summary[key] = dict(p95=float(np.percentile(values, 95)), max=float(values.max()),
                            median=float(np.median(values)), worst_trial=ok[values.argmax()]["id"])
    deltas = np.array([r["delta_xyz_mm"] + r["delta_rotvec_deg"] for r in ok])
    summary["std_xyz_mm"] = deltas[:, :3].std(axis=0, ddof=1).tolist()
    summary["std_rotvec_deg"] = deltas[:, 3:].std(axis=0, ddof=1).tolist()
    summary["covariance_xyz_mm_rotvec_deg"] = np.cov(deltas, rowvar=False).tolist()
    return summary


def stability(samples, X, workspace_cam, *, mode, repeats=100, seed=42):
    """Resample complete poses. Never include check poses in a solve."""
    rng = np.random.default_rng(seed)
    n = len(samples)
    if n < 40 or repeats < 1:
        raise ValueError("need >=40 poses and positive repeats")
    indices = np.arange(n)
    sets = {
        "bootstrap": [rng.choice(n, n, replace=True) for _ in range(repeats)],
        "subset30": [rng.choice(n, 30, replace=False) for _ in range(repeats)],
        "leave_one_out": [np.delete(indices, i) for i in indices],
    }
    output = dict(seed=seed, weighting=mode, workspace_camera_m=workspace_cam.tolist())
    for label, draws in sets.items():
        rows = []
        for k, selection in enumerate(draws):
            row = dict(id=k, indices=selection.tolist())
            if label == "leave_one_out":
                row["omitted"] = samples[k]["label"]
            try:
                x, _, solver, metrics, _ = cal.solve_eye_to_hand(
                    cv2, [samples[i] for i in selection], weighting=mode, verbose=False)
                info = metrics["global_reprojection"]
                if not info["accepted"]:
                    raise ValueError(info["reason"])
                delta = (x[:3, 3] - X[:3, 3]) * 1000
                rotvec = np.degrees(Rotation.from_matrix(x[:3, :3] @ X[:3, :3].T).as_rotvec())
                shifts = workspace_cam @ (x[:3, :3]-X[:3, :3]).T * 1000 + delta
                row.update(solver=solver, delta_xyz_mm=delta.tolist(), delta_rotvec_deg=rotvec.tolist(),
                           translation_mm=float(np.linalg.norm(delta)), rotation_deg=float(np.linalg.norm(rotvec)),
                           max_workspace_shift_mm=float(np.linalg.norm(shifts, axis=1).max()),
                           normalized_condition=info["normalized_condition"])
            except (RuntimeError, ValueError, np.linalg.LinAlgError, cv2.error) as exc:
                row["error"] = str(exc)
            rows.append(row)
            if (k+1) % 10 == 0:
                print(f"[{label}] {k+1}/{len(draws)}", flush=True)
        output[label] = dict(summary=summarize(rows), trials=rows)
    return output


def observe_center(camera, detector, config, *, count=15):
    """Read a stationary board center in RGB optical metres, without any robot FK or extrinsic."""
    from calibration.charuco_board import SIZE
    center = np.array([config.square_mm * SIZE / 2000] * 2 + [0., 1.])
    points = []
    stamps = set()
    deadline = time.monotonic() + 10.
    # Drop queued images from the previous position after the operator prompt.
    for _ in range(5):
        camera.next_frame(1.)
    while len(points) < count and time.monotonic() < deadline:
        rgb, _, K, D, meta = camera.next_frame(1.)
        if meta["timestamp_ms"] in stamps:
            continue
        stamps.add(meta["timestamp_ms"])
        detection, _ = cal.detect_target(cv2, detector, rgb, K, D, config, None)
        if detection is not None:
            points.append((detection[1] @ center)[:3])
    if len(points) < count:
        raise TimeoutError(f"有效观测只有 {len(points)}/{count} 帧，请调整板面角度、距离及光照")
    median = np.median(points, axis=0)
    spread = float(np.max(np.linalg.norm(points - median, axis=1)) * 1000)
    return median, spread


def observe(args):
    meta = json.loads((args.fit / "calibration.json").read_text(encoding="utf-8"))
    from calibration.charuco_board import geometry
    square = meta["target"]["square_length_m"] * 1000
    if meta["target"] != geometry(square):
        raise ValueError("不匹配的 ChArUco 板")
    width, height = meta["camera"]["rgb_resolution"]
    options = ["--preview-only", "--target", "charuco", "--serial", meta["camera"]["serial"],
               "--square-mm", str(square), "--width", str(width), "--height", str(height),
               "--camera-name", args.camera_name]
    if args.no_launch_driver:
        options.append("--no-launch-driver")
    config = cal.parse_args(options)
    detector = cal.make_target_detector(cv2, config)
    with args.path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(acceptance.HEADER)
        camera = cal.OrbbecCamera(config)
        try:
            for site in acceptance.SITES:
                while True:
                    input(f"[{site}] 将棋盘中心固定到参考位置，静止后回车采集，Ctrl+C 停止 ")
                    try:
                        xyz, spread = observe_center(camera, detector, config)
                    except TimeoutError as exc:
                        print(exc)
                        continue
                    print(f"{site} camera XYZ (m) {xyz}, 最大偏离中位点 {spread:.2f} mm")
                    if input("输入 y 保存此点，其他输入重采 ").strip().lower() == "y":
                        writer.writerow([site, *xyz, "", "", ""])
                        stream.flush()
                        break
        finally:
            camera.close()
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    template = commands.add_parser("template", help="Write blank independent measurements CSV")
    template.add_argument("path", type=Path)
    camera = commands.add_parser("observe", help="Camera-only measurement of 18 board centers")
    camera.add_argument("--fit", type=Path, required=True)
    camera.add_argument("--camera-name", default="gemini")
    camera.add_argument("--no-launch-driver", action="store_true")
    camera.add_argument("path", type=Path)
    analysis = commands.add_parser("analyze", help="Compare weighting and refit pose resamples")
    validation = commands.add_parser("validate", help="Evaluate and export only when every limit passes")
    for cmd in (analysis, validation):
        cmd.add_argument("--fit", type=Path, required=True)
        cmd.add_argument("--check", type=Path, required=True)
        cmd.add_argument("--points", type=Path, required=cmd is validation)
        cmd.add_argument("--out", type=Path, required=True, help="New directory only")
    analysis.add_argument("--repeats", type=int, default=100)
    analysis.add_argument("--seed", type=int, default=42)
    validation.add_argument("--source", required=True, help="Independent measurement method and record ID")
    args = parser.parse_args(argv)
    if args.command == "observe":
        return observe(args)
    if args.command == "template":
        with args.path.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(acceptance.HEADER)
            writer.writerows([[site] + [""] * 6 for site in acceptance.SITES])
        return 0

    fit, samples, held = acceptance.load_batches(args.fit, args.check)
    points = acceptance.read_points(args.points) if args.points else None
    meta = dict(fit_digest=acceptance.digest(fit), fit=str(args.fit), check=str(args.check),
                created=datetime.now(timezone.utc).isoformat())
    if args.command == "validate":
        report, result = acceptance.validate(fit, samples, held, points, args.source)
        args.out.mkdir(parents=True, exist_ok=False)
        write(args.out / "acceptance.json", dict(meta, **report, evidence=result["validation_evidence"]))
        print("PASS" if report["passed"] else "FAIL", report["failed"], args.out / "acceptance.json")
        if not report["passed"]:
            return 2
        write(args.out / "validated.json", result)
        return 0

    X = acceptance.rigid(fit["T_base_camera"])
    if points is None:
        workspace = np.stack([s["T_camera_tag"][:3, 3] for s in held])
        meta["workspace_source"] = "check board origins (proxy)"
    else:
        acceptance.physical_errors(X, points)
        workspace = np.array([points[k][:3] for k in acceptance.SITES])
        meta["workspace_source"] = "independent reference points"
    if args.repeats < 1 or args.seed < 0:
        parser.error("positive repeats and nonnegative seed required")
    args.out.mkdir(parents=True, exist_ok=False)
    ab = compare(samples, held)
    write(args.out / "weights.json", dict(meta, strategies=ab))
    mode = fit.get("global_reprojection", {}).get("weighting", "raw")
    stats = stability(samples, X, workspace, mode=mode, repeats=args.repeats, seed=args.seed)
    write(args.out / "stability.json", dict(meta, **stats))
    for name in ("bootstrap", "subset30", "leave_one_out"):
        summary = stats[name]["summary"]
        print(name, summary["successful"], "/", summary["attempted"], summary.get("translation_mm"))
    return 2 if (any("error" in row or not row["global_reprojection"]["accepted"] for row in ab.values())
                 or any(stats[k]["summary"]["failed"] for k in ("bootstrap", "subset30", "leave_one_out"))) else 0


if __name__ == "__main__":
    raise SystemExit(main())
