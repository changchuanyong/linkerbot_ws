#!/usr/bin/env python3
"""Plot the first diverse grasp shortlist in the object frame."""
from __future__ import annotations

import runlog

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "conveyor_grasp_bundle" / "scripts"))

import plan_pipe_grasp as planner  # noqa: E402
from conveyor_dn110 import geometry  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--library", type=Path,
        default=ROOT / "conveyor_grasp_bundle/grasp_library/library.json",
    )
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "grasp_rgbd/object_centric_10_candidates.png",
    )
    args = parser.parse_args()

    library = json.loads(args.library.read_text(encoding="utf-8"))
    recommended = set(library.get("recommended_candidate_ids", []))
    candidates = planner.select_grasp_candidates(
        library["candidates"], args.limit, recommended, "diverse")
    _, vertices, _ = geometry()
    vertices = np.asarray(vertices, dtype=float) * 1000.0

    group_colors = {
        ("four_inside_thumb_outside", "left"): "#1565c0",
        ("four_inside_thumb_outside", "right"): "#42a5f5",
        ("thumb_inside_four_outside", "left"): "#c62828",
        ("thumb_inside_four_outside", "right"): "#ef5350",
    }
    points = []
    for index, candidate in enumerate(candidates, 1):
        position = np.asarray(candidate["position_object_m"], dtype=float) * 1000.0
        rotation = planner.quat_wxyz_to_matrix(candidate["quaternion_object_wxyz"])
        points.append((index, candidate, position, rotation))

    fig = plt.figure(figsize=(16, 11), facecolor="white")
    axes = [
        fig.add_subplot(221),
        fig.add_subplot(222),
        fig.add_subplot(223),
        fig.add_subplot(224, projection="3d"),
    ]

    def draw_2d(ax, horizontal, vertical, title):
        # Keep the CAD mesh faint so the candidate spread remains readable.
        ax.scatter(vertices[:, horizontal], vertices[:, vertical], s=0.25,
                   c="#b0bec5", alpha=0.22, linewidths=0, label="CAD mesh")
        for index, candidate, position, rotation in points:
            color = group_colors.get(
                (candidate.get("grasp_mode"), candidate.get("mouth_id")), "#6a1b9a")
            ax.scatter(position[horizontal], position[vertical], s=55,
                       color=color, edgecolor="black", linewidth=0.5, zorder=4)
            ax.text(position[horizontal] + 3, position[vertical] + 2,
                    str(index), fontsize=9, weight="bold", color=color)
            # Palm local z axis is shown as an orientation cue.
            direction = rotation[:, 2] * 22.0
            ax.arrow(position[horizontal], position[vertical],
                     direction[horizontal], direction[vertical],
                     width=0.35, head_width=3.5, head_length=4.0,
                     length_includes_head=True, color=color, alpha=0.8,
                     zorder=3)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(("x" if horizontal == 0 else "y" if horizontal == 1 else "z") + " (mm)")
        ax.set_ylabel(("x" if vertical == 0 else "y" if vertical == 1 else "z") + " (mm)")
        ax.set_title(title)
        ax.grid(True, alpha=0.25)

    draw_2d(axes[0], 0, 1, "Object top view: x-y")
    draw_2d(axes[1], 0, 2, "Object side view: x-z")
    draw_2d(axes[2], 1, 2, "Object end view: y-z")

    ax3 = axes[3]
    ax3.scatter(vertices[::8, 0], vertices[::8, 1], vertices[::8, 2],
                s=0.35, c="#b0bec5", alpha=0.16, linewidths=0)
    for index, candidate, position, rotation in points:
        color = group_colors.get(
            (candidate.get("grasp_mode"), candidate.get("mouth_id")), "#6a1b9a")
        ax3.scatter(*position, s=55, color=color, edgecolor="black",
                    linewidth=0.5, depthshade=False)
        ax3.text(position[0], position[1], position[2] + 5, str(index),
                 fontsize=9, weight="bold", color=color)
        direction = rotation[:, 2] * 22.0
        ax3.quiver(*position, *direction, color=color, linewidth=1.2,
                   arrow_length_ratio=0.22)
    ax3.set_xlabel("x (mm)")
    ax3.set_ylabel("y (mm)")
    ax3.set_zlabel("z (mm)")
    ax3.set_title("Object-centric 3D")
    ax3.view_init(elev=24, azim=-58)

    handles = []
    labels = []
    for group, color in group_colors.items():
        if any((c.get("grasp_mode"), c.get("mouth_id")) == group for c in candidates):
            handles.append(plt.Line2D([0], [0], marker="o", color="w",
                                      markerfacecolor=color, markeredgecolor="black",
                                      markersize=8))
            labels.append(f"{group[0]} / {group[1]}")
    fig.legend(handles, labels, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 0.985), frameon=False, fontsize=9)

    rows = []
    for index, candidate, position, _ in points:
        rows.append(
            f"{index}: {candidate['candidate_id']} | "
            f"{candidate.get('grasp_mode')} / {candidate.get('mouth_id')} | "
            f"palm=({position[0]:.1f}, {position[1]:.1f}, {position[2]:.1f}) mm"
        )
    fig.text(0.02, 0.015, "\n".join(rows), family="monospace", fontsize=8.5,
             va="bottom")
    fig.suptitle(
        f"dn110mm-U009 object-centric diverse shortlist ({len(candidates)} candidates)",
        fontsize=15, weight="bold", y=0.995,
    )
    fig.tight_layout(rect=(0, 0.15, 1, 0.94))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, bbox_inches="tight")
    print(args.output)
    for index, candidate, position, _ in points:
        print(index, candidate["candidate_id"], candidate.get("grasp_mode"),
              candidate.get("mouth_id"), position.tolist())
    return 0


if __name__ == "__main__":
    with runlog.session('plot_object_centric_candidates'):
        raise SystemExit(main())
