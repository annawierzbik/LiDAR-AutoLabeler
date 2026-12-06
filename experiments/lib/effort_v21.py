"""Annotator-effort model v2.1 (ADR 0034): v2 plus the track-level alternative of the tool.

v2 (experiments/lib/effort_v2.py, ADR 0032) corrects every predicted track frame by frame: one edit
per box below tau_fix, identity switches, and key boxes for the uncovered runs anchored by the
track's boxes. The tool also offers `reject_track` (one operation for all boxes of a track); after it
the object is drawn again with key boxes exactly like a missed object. v2.1 charges, per GT track,
the cheapest choice of which of its assigned predicted tracks to reject:

    cost(g) = min over R subset of P(g) of
              |R|                                         reject_track, one per rejected track
            + fixes(g, P(g) - R)                          boxes of the kept tracks below tau_fix
            + switches(g, P(g) - R)                       changes of the covering kept track
            + keys(g, P(g) - R)                           key boxes of the runs left uncovered

P(g) = the predicted tracks assigned to GT track g (v1 matching, many-to-one). With R empty this is
exactly the v2 cost of g. The minimum is exact (all subsets) for |P(g)| <= MAX_EXACT, otherwise
greedy (reject the track whose removal lowers the cost most, while it does). `n_delete` (false
tracks) is the same as in v1/v2.
"""
from __future__ import annotations

import itertools
from collections import defaultdict
from collections.abc import Mapping, Sequence

from common.boxes import BoundingBox3D
from common.geometry import iou_3d
from experiments.lib.effort import check_inputs, match_tracks
from experiments.lib.effort_v2 import _runs, run_key_plan
from verification.interpolation import MAX_GAP

OPERATIONS_V21 = ("n_delete", "n_reject_tracks", "n_fix_boxes", "n_id_switches", "n_key_boxes")
DEFAULT_WEIGHTS_V21 = dict.fromkeys(OPERATIONS_V21, 1.0)
MAX_EXACT = 10
_INFO = ("n_add_tracks", "n_keys_copyable", "n_gt_tracks_with_reject", "n_greedy_gt_tracks",
         "n_initial_fill_boxes", "v2_cost")


def track_cost(boxes: Mapping[int, BoundingBox3D], cover: Mapping[int, tuple], keep: set, tau_fix: float,
               max_gap: int = MAX_GAP) -> dict:
    """Cost parts of one GT track. `boxes`: frame -> GT box; `cover`: frame -> (pred tid, iou, pred
    box) of the frames covered by an assigned predicted track; only tracks in `keep` count."""
    frames = sorted(boxes)
    anchors, fixes, switches, last = {}, 0, 0, None
    for f in frames:
        c = cover.get(f)
        if c is None or c[0] not in keep:
            continue
        pt, v, pbox = c
        if v < tau_fix:
            fixes += 1
            anchors[f] = boxes[f]
        else:
            anchors[f] = pbox
        if last is not None and pt != last:
            switches += 1
        last = pt
    keys = copyable = 0
    uncovered = {f for f in frames if f not in anchors}
    for s, e in _runs(frames, uncovered):
        run = [boxes[f] for f in frames[s:e]]
        plan = run_key_plan(run, tau_fix, anchors.get(frames[s] - 1), anchors.get(frames[e - 1] + 1), max_gap)
        keys += len(plan)
        copyable += sum(1 for i in plan if frames[s + i] - 1 in boxes
                        and iou_3d(boxes[frames[s + i] - 1], run[i]) >= tau_fix)
    return {"fixes": fixes, "switches": switches, "keys": keys, "copyable": copyable}


def _total(parts: Mapping[str, int], n_reject: int, w: Mapping[str, float]) -> float:
    return (w["n_reject_tracks"] * n_reject + w["n_fix_boxes"] * parts["fixes"]
            + w["n_id_switches"] * parts["switches"] + w["n_key_boxes"] * parts["keys"])


def best_rejection(boxes, cover, tracks: Sequence[int], tau_fix: float, w, max_gap: int = MAX_GAP):
    """(rejected set, cost parts, exact?) minimising the cost of one GT track; ties: fewer rejects,
    then the lexicographically smallest set of track ids."""
    tracks = sorted(tracks)
    if len(tracks) <= MAX_EXACT:
        best = None
        for r in range(len(tracks) + 1):
            for rej in itertools.combinations(tracks, r):
                parts = track_cost(boxes, cover, set(tracks) - set(rej), tau_fix, max_gap)
                c = _total(parts, len(rej), w)
                if best is None or c < best[0]:
                    best = (c, set(rej), parts)
        return best[1], best[2], True
    rej: set = set()
    parts = track_cost(boxes, cover, set(tracks), tau_fix, max_gap)
    cur = _total(parts, 0, w)
    while True:
        trials = [(_total(p := track_cost(boxes, cover, set(tracks) - rej - {t}, tau_fix, max_gap), len(rej) + 1, w), t, p)
                  for t in tracks if t not in rej]
        if not trials:
            break
        c, t, p = min(trials, key=lambda x: (x[0], x[1]))
        if c >= cur:
            break
        rej.add(t)
        cur, parts = c, p
    return rej, parts, False


def effort_v21(
    gt_frames: Sequence[Sequence[BoundingBox3D]],
    pred_frames: Sequence[Sequence[BoundingBox3D]],
    thresholds: Mapping[str, Mapping[str, float]] | None = None,
    weights: Mapping[str, float] | None = None,
    max_gap: int = MAX_GAP,
    n_initial_fill_boxes: int = 0,
) -> dict:
    """Effort counts (model v2.1) for one sequence; `pred_frames` as for effort_v2 (after the tool's
    initial fill and the FOV crop)."""
    th = check_inputs(gt_frames, pred_frames, thresholds)
    w = {**DEFAULT_WEIGHTS_V21, **(weights or {})}
    unknown_w = set(w) - set(OPERATIONS_V21)
    if unknown_w:
        raise ValueError(f"unknown effort v2.1 weights {sorted(unknown_w)}")
    gt_boxes, pred_tracks, frame_matches, assigned = match_tracks(gt_frames, pred_frames, th)
    per_track: dict[int, dict[int, BoundingBox3D]] = defaultdict(dict)
    for k, frame in enumerate(gt_frames):
        for g in frame:
            per_track[g.track_id][k] = g
    owners: dict[int, list[int]] = defaultdict(list)
    for pt, gid in assigned.items():
        owners[gid].append(pt)

    tot = dict.fromkeys(("rejects", "fixes", "switches", "keys", "copyable", "with_reject", "greedy"), 0)
    v2_cost = manual = 0.0
    for gid, boxes in per_track.items():
        tau_fix = th[boxes[min(boxes)].label]["tau_fix"]
        cover = {}
        for k in boxes:
            m = frame_matches[k].get(gid)
            if m is not None and assigned.get(m[0]) == gid:
                cover[k] = (m[0], m[1], m[3])
        tracks = owners.get(gid, [])
        base = track_cost(boxes, cover, set(tracks), tau_fix, max_gap)
        v2_cost += _total(base, 0, w)
        manual += track_cost(boxes, {}, set(), tau_fix, max_gap)["keys"]
        rej, parts, exact = best_rejection(boxes, cover, tracks, tau_fix, w, max_gap) if tracks else (set(), base, True)
        tot["rejects"] += len(rej)
        tot["with_reject"] += bool(rej)
        tot["greedy"] += not exact
        for k in ("fixes", "switches", "keys", "copyable"):
            tot[k] += parts[k]

    n_delete = len(pred_tracks - set(assigned))
    counts = {
        "n_delete": n_delete,
        "n_reject_tracks": tot["rejects"],
        "n_fix_boxes": tot["fixes"],
        "n_id_switches": tot["switches"],
        "n_key_boxes": tot["keys"],
        "n_add_tracks": len(set(gt_boxes) - set(owners)),
        "n_keys_copyable": tot["copyable"],
        "n_gt_tracks_with_reject": tot["with_reject"],
        "n_greedy_gt_tracks": tot["greedy"],
        "n_initial_fill_boxes": n_initial_fill_boxes,
        "v2_cost": v2_cost + w["n_delete"] * n_delete,
        "n_manual_keys": int(manual),
        "n_manual_boxes": sum(len(v) for v in gt_boxes.values()),
        "n_gt_tracks": len(gt_boxes),
        "n_pred_tracks": len(pred_tracks),
    }
    return {**counts, **_ratio(counts, w), "weights": w, "thresholds": th, "max_gap": max_gap, "model": "v2.1"}


def _ratio(counts: Mapping[str, float], w: Mapping[str, float]) -> dict:
    cost = sum(w[op] * counts[op] for op in OPERATIONS_V21)
    return {"effort_cost": cost,
            "effort_ratio": cost / counts["n_manual_keys"] if counts["n_manual_keys"] else 0.0,
            "effort_ratio_per_box": cost / counts["n_manual_boxes"] if counts["n_manual_boxes"] else 0.0}


def pool_effort_v21(per_sequence: Sequence[Mapping]) -> dict:
    if not per_sequence:
        raise ValueError("no sequences")
    w = per_sequence[0]["weights"]
    if any(s["weights"] != w for s in per_sequence):
        raise ValueError("sequences were scored with different weights")
    keys = (*OPERATIONS_V21, *_INFO, "n_manual_keys", "n_manual_boxes", "n_gt_tracks", "n_pred_tracks")
    t = {k: sum(s[k] for s in per_sequence) for k in keys}
    return {**t, **_ratio(t, w), "weights": w, "model": "v2.1"}
