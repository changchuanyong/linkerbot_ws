"""Three-stage batch IK and optional static mesh screening."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .batch_inputs import STAGES, Variants, coarse, refine


@dataclass(frozen=True)
class Endpoint:
    joints: np.ndarray
    gap: float | None


class Search:
    def __init__(self, data, solver, geometry):
        self.data = data
        self.solver = solver
        self.geometry = geometry

    def stage(self, matrices, stage, primary=None, contact=None):
        if not len(matrices):
            return {}, {"tested": 0, "ik_hits": 0, "selected": 0, "ik_ms": 0., "collision_ms": 0.}
        if primary is None:
            primary = np.broadcast_to(self.data.seed, (len(matrices), 7)).copy()
        start = perf_counter()
        joints, valid = self.solver.solve(matrices, primary)
        ik_ms = (perf_counter()-start)*1000
        rows, slots = np.where(valid)
        start = perf_counter()
        if self.geometry is not None and len(rows):
            reference = None if contact is None else contact[rows]
            clearance = self.geometry.clearance(joints[rows, slots], stage, reference)
        else:
            clearance = [None]*len(rows)
        collision_ms = (perf_counter()-start)*1000
        selected = {}
        scores = {}
        for row, slot, gap in zip(rows, slots, clearance, strict=True):
            if gap is not None and (not np.isfinite(gap) or gap < 0):
                continue
            q = joints[row, slot]
            travel = np.max(np.abs(q-primary[row]))
            if row not in selected or travel < scores[row]:
                selected[int(row)] = Endpoint(q, None if gap is None else float(gap))
                scores[int(row)] = travel
        metrics = dict(tested=len(matrices), ik_hits=int(valid.any(1).sum()), selected=len(selected), ik_ms=ik_ms,
                       collision_ms=collision_ms)
        return selected, metrics

    def chain(self, variants):
        targets = variants.targets
        pre, first = self.stage(targets[0], "pre")
        indices = np.array(list(pre), dtype=int)
        grasp, second = self.stage(targets[1, indices], "grasp", np.array([e.joints for e in pre.values()]))
        active = np.array(list(grasp), dtype=int)
        lift, third = self.stage(targets[2, indices[active]], "lift", np.array([e.joints for e in grasp.values()]),
                                 contact=targets[1, indices[active]])
        results = []
        for final, endpoint in lift.items():
            second_row = active[final]
            variant = indices[second_row]
            selected = (pre[variant], grasp[second_row], endpoint)
            params = variants.params[variant]
            results.append(dict(
                candidate_id=self.data.ids[variants.parents[variant]],
                params=dict(zip(("distance_m", "azimuth_deg", "roll_deg"), params.tolist(), strict=True)) if len(params) else None,
                joint_positions={name: e.joints.tolist() for name, e in zip(STAGES, selected, strict=True)},
                target_matrices={name: targets[k, variant].tolist() for k, name in enumerate(STAGES)},
                clearance_m={name: e.gap for name, e in zip(STAGES, selected, strict=True)}))
        return dict(pre=first, grasp=second, lift=third, results=results,
                    unique_results=len({r["candidate_id"] for r in results})), pre

    def original(self):
        variants = Variants(np.arange(len(self.data.ids)), np.empty((len(self.data.ids), 0)), self.data.targets)
        independent = {}
        for i, stage in enumerate(STAGES):
            contact = self.data.targets[1] if stage == "lift" else None
            selected, metrics = self.stage(self.data.targets[i], stage, contact=contact)
            independent[stage] = dict(metrics, selected_ids=[self.data.ids[j] for j in selected])
        chain, _ = self.chain(variants)
        return dict(independent=independent, chain=chain)

    def search(self, distances, azimuths, rolls, fine_parents, fine_step, all_anchors=False):
        # Use contact IK to guide the search. A wrist variant still needs to pass its own IK and collision check.
        mesh = self.geometry
        self.geometry = None
        try:
            anchors, metrics = self.stage(self.data.targets[1], "grasp")
        finally:
            self.geometry = mesh
        anchor_ids = np.arange(len(self.data.ids)) if all_anchors else sorted(anchors)
        variants = coarse(self.data, anchor_ids, distances, azimuths, rolls)
        first, pre = self.chain(variants)
        gap = {i: (e.gap if e.gap is not None else 0.) for i, e in pre.items()}
        detail = refine(self.data, variants, gap, fine_parents, fine_step) if fine_parents else None
        second, _ = self.chain(detail) if detail is not None else (None, None)
        return dict(anchors=metrics, coarse=first, fine=second)
