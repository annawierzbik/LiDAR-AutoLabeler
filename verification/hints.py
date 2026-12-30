"""Hints for objects the system missed (docs/adr/0041; E10 source A of ADR 0039). No torch, no GUI.

A hint candidate of frame t is a detection of the session's model with score in
[hint_min_score, score_threshold) whose BEV IoU with every box of the tracker output of frame t is
<= MAX_BEV_IOU_WITH_SYSTEM and whose center is in the detector's view; the tracker output is taken in
that same view (E10). A hint is shown in a session frame unless it was dismissed there or a box of the
session in that frame (any status) overlaps it with BEV IoU > MAX_BEV_IOU_WITH_SYSTEM.

    view = view_mask(fov, calib)                       # "camera" / "azimuth:<deg>" / "none"
    hints = hint_candidates(dets, tracked, 0.6, 0.4, view)
    visible_hints(frame_hints, session_boxes, dismissed_ids)
    choose_track(session, frame, hint_box)             # section 4a: (track id, joined)
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

from common.boxes import BoundingBox3D
from common.geometry import bev_iou

MAX_BEV_IOU_WITH_SYSTEM = 0.1      # E10 (fixed)
SOURCE = "E10 A"


def view_mask(fov: str, calib=None) -> Callable[[np.ndarray], np.ndarray] | None:
    """A mask function on (N, 3) LiDAR points for the resolved crop of a run (detection.fov.describe):
    "camera" -> Calibration.in_image_fov (as E10), "azimuth:<deg>" -> the wedge, "none" -> None."""
    from detection.fov import azimuth_mask, calibration_of

    if fov == "none":
        return None
    if fov == "camera":
        cal = calibration_of(calib)
        if cal is None:
            raise ValueError("the camera view needs a calibration")
        return cal.in_image_fov
    if fov.startswith("azimuth:"):
        theta = float(fov.split(":", 1)[1])
        return lambda p: azimuth_mask(np.asarray(p)[:, :3], theta)
    raise ValueError(f"unknown view {fov!r}")


def in_view(boxes: Sequence[BoundingBox3D], mask) -> list[BoundingBox3D]:
    """The boxes whose center is in the view (all of them without a mask)."""
    if mask is None or not boxes:
        return list(boxes)
    keep = mask(np.array([b.center for b in boxes]))
    return [b for b, k in zip(boxes, keep, strict=True) if k]


def hint_candidates(dets: Sequence[BoundingBox3D], tracked: Sequence[BoundingBox3D], threshold: float,
                    min_score: float, mask=None, iou_max: float = MAX_BEV_IOU_WITH_SYSTEM) -> list[BoundingBox3D]:
    """E10 `candidate_a` at s_min = `min_score`: detections with score in [min_score, threshold), BEV IoU
    <= iou_max with every box of the tracker output in the view, center in the view; ordered by
    descending score (stable), which gives the hint ids <frame>:<k>."""
    system = in_view(tracked, mask)
    out = [d for d in dets if min_score <= d.score < threshold and not any(bev_iou(d, s) > iou_max for s in system)]
    out = in_view(out, mask)
    return sorted(out, key=lambda d: -d.score)


def hint_id(frame: int, k: int) -> str:
    return f"{frame}:{k}"


def parse_hint_id(hid: str) -> tuple[int, int]:
    try:
        f, k = str(hid).split(":")
        return int(f), int(k)
    except ValueError:
        raise ValueError(f"not a hint id: {hid!r} (expected <frame>:<k>)") from None


def _may_overlap(a: BoundingBox3D, b: BoundingBox3D) -> bool:
    """Cheap reject before the polygon IoU: footprints farther apart than their half diagonals."""
    ra, rb = math.hypot(a.dx, a.dy) / 2, math.hypot(b.dx, b.dy) / 2
    return math.hypot(a.x - b.x, a.y - b.y) < ra + rb


def covered(hint: BoundingBox3D, boxes: Sequence[BoundingBox3D], iou_max: float = MAX_BEV_IOU_WITH_SYSTEM) -> bool:
    """A box of the session lies over the hint (BEV IoU > iou_max)."""
    return any(_may_overlap(hint, b) and bev_iou(hint, b) > iou_max for b in boxes)


def visible_hints(frame: int, hints: Sequence[BoundingBox3D], boxes: Sequence[BoundingBox3D],
                  dismissed: set[str]) -> list[tuple[str, BoundingBox3D]]:
    """(id, box) of the hints of one session frame that are shown: not dismissed, not covered by a box
    of the session in that frame (pending, accepted, edited, manual, interpolated or rejected)."""
    return [(hint_id(frame, k), h) for k, h in enumerate(hints)
            if hint_id(frame, k) not in dismissed and not covered(h, boxes)]


def choose_track(frames: dict[int, list], frame: int, box: BoundingBox3D, max_gap: int,
                 key_statuses, rejected, gates: dict[str, float]) -> int | None:
    """Section 4a: the track id an accepted hint box in `frame` joins, or None (a new track).

    `frames`: session frame -> its Annotation list. A candidate track has a key box (status in
    `key_statuses`) in some frame f with 1 <= |f - frame| <= max_gap; its box in the nearest such frame
    (on a tie before / after, the one with the smaller center distance) has the hint's class and a
    BEV center within gates[class] of the hint; and it has no box other than a rejected one in `frame`.
    The smallest center distance wins; on an exact tie the lower track id."""
    gate = gates.get(box.label)
    if gate is None:
        return None
    taken = {a.box.track_id for a in frames.get(frame, []) if a.status is not rejected}
    nearest: dict[int, tuple[int, float, BoundingBox3D]] = {}     # track -> (|df|, distance, box)
    for f in range(max(0, frame - max_gap), frame + max_gap + 1):
        if f == frame or f not in frames:
            continue
        for a in frames[f]:
            tid = a.box.track_id
            if tid is None or tid in taken or a.status not in key_statuses:
                continue
            cand = (abs(f - frame), math.hypot(a.box.x - box.x, a.box.y - box.y), a.box)
            if tid not in nearest or cand[:2] < nearest[tid][:2]:
                nearest[tid] = cand
    fits = [(d, tid) for tid, (_, d, b) in nearest.items() if b.label == box.label and d <= gate]
    return min(fits)[1] if fits else None


def next_hint(visible_by_frame: dict[int, list[str]], frame: int, after: str | None) -> tuple[int, str] | None:
    """The next visible hint in (frame, k) order, wrapping around like next_pending: after the hint
    `after` (which may be gone already), or without one the first hint in `frame` or later.
    (frame, id), or None when no hint is visible."""
    order = sorted((f, parse_hint_id(h)[1], h) for f, hs in visible_by_frame.items() for h in hs)
    if not order:
        return None
    start = (frame, -1) if after is None else parse_hint_id(after)
    f, _, h = next((x for x in order if x[:2] > start), order[0])
    return f, h
