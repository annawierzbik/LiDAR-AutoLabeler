"""CLEAR MOT with an optimal assignment, to measure the greedy step of evaluation/tracking_metrics.py.

TrackingEvaluator (the system's) keeps last frame's correspondences and then matches the remaining
GT/track pairs greedily by descending IoU. CLEAR MOT (Bernardin & Stiefelhagen 2008) matches the
remaining pairs with an optimal assignment. HungarianTrackingEvaluator.update is a copy of
TrackingEvaluator.update with only step 2 replaced by scipy's linear_sum_assignment maximising the
total IoU over the pairs with IoU >= match_iou; the continuity step, ignore regions, IDS, FRAG and
MT/ML are the same code. tests/test_experiments/test_hungarian_eval.py fails when
TrackingEvaluator.update changes, so the copy cannot drift silently.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from common.geometry import iou_matrix
from evaluation.tracking_metrics import TrackingEvaluator


def greedy_pairs(candidates) -> set[tuple[int, int]]:
    """Step 2 of TrackingEvaluator.update: (iou, i, j) candidates taken by descending IoU."""
    out, used_i, used_j = set(), set(), set()
    for _, i, j in sorted(candidates, reverse=True):
        if i not in used_i and j not in used_j:
            out.add((i, j))
            used_i.add(i)
            used_j.add(j)
    return out


def optimal_pairs(candidates) -> set[tuple[int, int]]:
    """Maximum total IoU over the candidate pairs (each GT and track used at most once)."""
    if not candidates:
        return set()
    rows = sorted({i for _, i, _ in candidates})
    cols = sorted({j for _, _, j in candidates})
    ri, cj = {v: k for k, v in enumerate(rows)}, {v: k for k, v in enumerate(cols)}
    gain = np.zeros((len(rows), len(cols)))
    allowed = np.zeros(gain.shape, dtype=bool)
    for v, i, j in candidates:
        gain[ri[i], cj[j]], allowed[ri[i], cj[j]] = v, True
    r, c = linear_sum_assignment(np.where(allowed, -gain, 1e6))
    return {(rows[a], cols[b]) for a, b in zip(r, c, strict=True) if allowed[a, b]}


class HungarianTrackingEvaluator(TrackingEvaluator):
    def __init__(self, match_iou: float = 0.3, ignore_iou: float = 0.3) -> None:
        super().__init__(match_iou, ignore_iou)
        self.frames_assignment_differs = 0     # frames where step 2 chose other pairs than greedy

    def update(self, gt, ignore, tracks) -> None:
        self.frame += 1
        gt, tracks = list(gt), list(tracks)
        self.num_gt += len(gt)
        for g in gt:
            self.gt_lifetime[g.track_id] += 1

        iou = iou_matrix(gt, tracks) if gt and tracks else np.zeros((len(gt), len(tracks)))
        for i, g in enumerate(gt):  # matches only between equal classes
            for j, t in enumerate(tracks):
                if g.label != t.label:
                    iou[i, j] = 0.0

        matches: dict[int, int] = {}  # gt index -> track index
        used_tracks = set()

        # 1. keep matches from the previous frame while still valid
        for i, g in enumerate(gt):
            prev_tid = self.prev_match.get(g.track_id)
            if prev_tid is None:
                continue
            for j, t in enumerate(tracks):
                if t.track_id == prev_tid and j not in used_tracks and iou[i, j] >= self.match_iou:
                    matches[i] = j
                    used_tracks.add(j)
                    break

        # 2. OPTIMAL assignment for the rest (the only change)
        candidates = [(iou[i, j], i, j)
                      for i in range(len(gt)) if i not in matches
                      for j in range(len(tracks)) if j not in used_tracks and iou[i, j] >= self.match_iou]
        chosen = optimal_pairs(candidates)
        if chosen != greedy_pairs(candidates):
            self.frames_assignment_differs += 1
        for i, j in sorted(chosen):
            matches[i] = j
            used_tracks.add(j)

        # 3. bookkeeping
        new_prev: dict[int, int] = {}
        for i, j in matches.items():
            gid, tid = gt[i].track_id, tracks[j].track_id
            if gid in self.last_track_of and self.last_track_of[gid] != tid:
                self.idsw += 1
            if gid in self.last_frame_tracked and self.last_frame_tracked[gid] < self.frame - 1:
                self.frag += 1
            self.last_track_of[gid] = tid
            self.last_frame_tracked[gid] = self.frame
            self.gt_tracked[gid] += 1
            new_prev[gid] = tid
            self.iou_sum += float(iou[i, j])
            self.num_matches += 1
        self.prev_match = new_prev

        self.fn += len(gt) - len(matches)
        unmatched = [j for j in range(len(tracks)) if j not in used_tracks]
        if unmatched and ignore:
            iou_ign = iou_matrix([tracks[j] for j in unmatched], list(ignore))
            unmatched = [j for k, j in enumerate(unmatched) if iou_ign[k].max() < self.ignore_iou]
        self.fp += len(unmatched)

    def summary(self) -> dict:
        out = super().summary()
        out["frames_assignment_differs"] = self.frames_assignment_differs
        return out
