"""Annotator-effort model v2 (ADR 0032): a missed object costs the key boxes the tool needs.

v1 (experiments/lib/effort.py) charges a wholly missed GT track one operation and every other
uncovered GT box one operation. v2 derives the cost of uncovered GT boxes from the operations of the
annotation tool (verification/session.py):

* predictions get the tool's initial fill first (`tool_initial_fill`: AnnotationSession.from_tracking
  interpolates holes of 1..MAX_GAP frames between the boxes of every predicted track);
* matching, `n_delete`, `n_fix_boxes` and `n_id_switches` are those of v1, on the filled predictions;
* uncovered GT boxes are split into runs (consecutive frames of one GT track, all uncovered); a run
  costs the minimum number of key boxes (add, copy or edit: one operation each) such that every
  other frame of the run is interpolated by the tool (hole <= MAX_GAP) with 3D IoU >= tau_fix to the
  GT (`run_keys`);
* the baseline is the same tool from scratch: `n_manual_keys` = the key boxes of every GT track with
  no predictions.

Cost = n_delete + n_fix_boxes + n_id_switches + n_key_boxes (unit weights by default).
effort_ratio = cost / n_manual_keys; effort_ratio_per_box = cost / n_manual_boxes.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence

from common.boxes import BoundingBox3D
from common.geometry import iou_3d
from experiments.lib.effort import check_inputs, match_tracks
from verification.interpolation import MAX_GAP, fill_plan, interpolate_box

OPERATIONS_V2 = ("n_delete", "n_fix_boxes", "n_id_switches", "n_key_boxes")
DEFAULT_WEIGHTS_V2 = dict.fromkeys(OPERATIONS_V2, 1.0)
_INFO = ("n_add_tracks", "n_missing_boxes", "n_keys_copyable", "n_runs", "n_initial_fill_boxes")


def tool_initial_fill(pred_frames: Sequence[Sequence[BoundingBox3D]], max_gap: int = MAX_GAP) -> list[list[BoundingBox3D]]:
    """The predicted boxes per frame after the tool's initial gap filling of every track (same code
    as AnnotationSession._fill_track: fill_plan over the track's boxes; frames are list indices)."""
    keys: dict[int, dict[int, BoundingBox3D]] = defaultdict(dict)
    for k, frame in enumerate(pred_frames):
        for b in frame:
            if b.track_id is not None:
                keys[b.track_id].setdefault(k, b)
    out = [list(f) for f in pred_frames]
    for tid in sorted(keys):
        for k, box in sorted(fill_plan(keys[tid], max_gap).items()):
            out[k].append(box)
    return out


def run_key_plan(gt_run: Sequence[BoundingBox3D], tau_fix: float, left: BoundingBox3D | None = None,
                 right: BoundingBox3D | None = None, max_gap: int = MAX_GAP) -> list[int]:
    """Indices into `gt_run` of the fewest key boxes for a run of consecutive uncovered frames.
    `left` / `right`: the anchor box in the frame just before / after the run (None = open side).
    A key box is the GT box; the boxes between two consecutive keys or anchors at most max_gap
    frames apart are interpolated by the tool and must each reach IoU >= tau_fix with their GT box.
    Exact minimum by dynamic programming; ties: the earlier predecessor."""
    n = len(gt_run)
    if n == 0:
        return []
    # positions: 0 = left anchor (if any), 1..n = run frames, n + 1 = right anchor (if any)
    box = {i + 1: g for i, g in enumerate(gt_run)}
    if left is not None:
        box[0] = left
    if right is not None:
        box[n + 1] = right

    def ok(a: int, b: int) -> bool:
        return all(iou_3d(interpolate_box(box[a], box[b], (f - a) / (b - a)), gt_run[f - 1]) >= tau_fix
                   for f in range(a + 1, b))

    inf = float("inf")
    cost = [inf] * (n + 2)          # cost[i]: fewest keys covering positions 1..i with a box at i
    parent = [-1] * (n + 2)
    if left is not None:
        cost[0] = 0
    end = n + 1 if right is not None else n
    for i in range(1, end + 1):
        own = 0 if i == n + 1 else 1
        if left is None and i == 1:
            cost[i] = 1
            continue
        for j in range(max(0, i - max_gap - 1), i):
            if cost[j] + own < cost[i] and ok(j, i):
                cost[i], parent[i] = cost[j] + own, j
    plan, i = [], end
    while i > 0:
        if i <= n:
            plan.append(i - 1)
        i = parent[i]
    return plan[::-1]


def run_keys(gt_run: Sequence[BoundingBox3D], tau_fix: float, left: BoundingBox3D | None = None,
             right: BoundingBox3D | None = None, max_gap: int = MAX_GAP) -> int:
    """Number of key boxes of `run_key_plan`."""
    return len(run_key_plan(gt_run, tau_fix, left, right, max_gap))


def _runs(frames: Sequence[int], uncovered: set[int]) -> list[tuple[int, int]]:
    """Index ranges [s, e) into `frames` (the sorted frames of one GT track) of maximal runs of
    uncovered boxes in consecutive frames."""
    out, s = [], None
    for i, f in enumerate(frames):
        if f in uncovered and s is not None and frames[i - 1] == f - 1:
            continue
        if s is not None:
            out.append((s, i))
            s = None
        if f in uncovered:
            s = i
    if s is not None:
        out.append((s, len(frames)))
    return out


def manual_keys(gt_frames: Sequence[Sequence[BoundingBox3D]], thresholds=None, max_gap: int = MAX_GAP) -> int:
    """Key boxes to label every GT track from scratch with the tool (manual mode, no predictions)."""
    th = check_inputs(gt_frames, [[] for _ in gt_frames], thresholds)
    return _key_cost(gt_frames, {}, th, max_gap)[0]


def _key_cost(gt_frames, anchors: Mapping[int, Mapping[int, BoundingBox3D]], th, max_gap) -> tuple[int, int, int, int]:
    """(key boxes, copyable keys, runs, uncovered boxes). `anchors`: gt tid -> {frame: final box} of
    covered frames; every other GT box is uncovered."""
    per_track: dict[int, dict[int, BoundingBox3D]] = defaultdict(dict)
    for k, frame in enumerate(gt_frames):
        for g in frame:
            per_track[g.track_id][k] = g
    keys = copyable = runs = missing = 0
    for tid, boxes in per_track.items():
        frames = sorted(boxes)
        cov = anchors.get(tid, {})
        uncovered = {f for f in frames if f not in cov}
        missing += len(uncovered)
        tau_fix = th[boxes[frames[0]].label]["tau_fix"]
        for s, e in _runs(frames, uncovered):
            run = [boxes[f] for f in frames[s:e]]
            first, last = frames[s], frames[e - 1]
            left, right = cov.get(first - 1), cov.get(last + 1)
            plan = run_key_plan(run, tau_fix, left, right, max_gap)
            keys += len(plan)
            runs += 1
            copyable += sum(1 for i in plan if frames[s + i] - 1 in boxes
                            and iou_3d(boxes[frames[s + i] - 1], run[i]) >= tau_fix)
    return keys, copyable, runs, missing


def effort_v2(
    gt_frames: Sequence[Sequence[BoundingBox3D]],
    pred_frames: Sequence[Sequence[BoundingBox3D]],
    thresholds: Mapping[str, Mapping[str, float]] | None = None,
    weights: Mapping[str, float] | None = None,
    max_gap: int = MAX_GAP,
    n_initial_fill_boxes: int = 0,
) -> dict:
    """Effort counts (model v2) for one sequence. `pred_frames` are the predictions after
    `tool_initial_fill` (and the evaluation's FOV crop); `n_initial_fill_boxes` is only recorded."""
    th = check_inputs(gt_frames, pred_frames, thresholds)
    w = {**DEFAULT_WEIGHTS_V2, **(weights or {})}
    unknown_w = set(w) - set(OPERATIONS_V2)
    if unknown_w:
        raise ValueError(f"unknown effort v2 weights {sorted(unknown_w)}")
    gt_boxes, pred_tracks, frame_matches, assigned = match_tracks(gt_frames, pred_frames, th)
    covered_gt = set(assigned.values())
    gt_box = {(k, g.track_id): g for k, f in enumerate(gt_frames) for g in f}

    anchors: dict[int, dict[int, BoundingBox3D]] = defaultdict(dict)
    n_fix = n_idsw = 0
    for gid in covered_gt:
        last = None
        for k in gt_boxes[gid]:
            m = frame_matches[k].get(gid)
            if m is None or assigned.get(m[0]) != gid:
                continue
            pt, v, cls, pbox = m
            if v < th[cls]["tau_fix"]:
                n_fix += 1
                anchors[gid][k] = gt_box[(k, gid)]     # fixed to the GT
            else:
                anchors[gid][k] = pbox                 # accepted as it is
            if last is not None and pt != last:
                n_idsw += 1
            last = pt

    n_keys, n_copy, n_runs, n_missing_all = _key_cost(gt_frames, anchors, th, max_gap)
    n_add_tracks = len(set(gt_boxes) - covered_gt)
    counts = {
        "n_delete": len(pred_tracks - set(assigned)),
        "n_fix_boxes": n_fix,
        "n_id_switches": n_idsw,
        "n_key_boxes": n_keys,
        "n_add_tracks": n_add_tracks,
        "n_missing_boxes": n_missing_all - sum(len(gt_boxes[g]) for g in set(gt_boxes) - covered_gt),
        "n_keys_copyable": n_copy,
        "n_runs": n_runs,
        "n_initial_fill_boxes": n_initial_fill_boxes,
        "n_manual_keys": _key_cost(gt_frames, {}, th, max_gap)[0],
        "n_manual_boxes": sum(len(v) for v in gt_boxes.values()),
        "n_gt_tracks": len(gt_boxes),
        "n_pred_tracks": len(pred_tracks),
    }
    return {**counts, **_ratio_v2(counts, w), "weights": w, "thresholds": th, "max_gap": max_gap, "model": "v2"}


def _ratio_v2(counts: Mapping[str, float], w: Mapping[str, float]) -> dict:
    cost = sum(w[op] * counts[op] for op in OPERATIONS_V2)
    return {"effort_cost": cost,
            "effort_ratio": cost / counts["n_manual_keys"] if counts["n_manual_keys"] else 0.0,
            "effort_ratio_per_box": cost / counts["n_manual_boxes"] if counts["n_manual_boxes"] else 0.0}


def pool_effort_v2(per_sequence: Sequence[Mapping]) -> dict:
    """Sum the counts of several sequences and recompute the ratios (weights must be equal)."""
    if not per_sequence:
        raise ValueError("no sequences")
    w = per_sequence[0]["weights"]
    if any(s["weights"] != w for s in per_sequence):
        raise ValueError("sequences were scored with different weights")
    keys = (*OPERATIONS_V2, *_INFO, "n_manual_keys", "n_manual_boxes", "n_gt_tracks", "n_pred_tracks")
    t = {k: sum(s[k] for s in per_sequence) for k in keys}
    return {**t, **_ratio_v2(t, w), "weights": w, "model": "v2"}
