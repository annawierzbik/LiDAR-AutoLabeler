"""Detection AP by distance of the object from the sensor (E1).

Distance of a box = horizontal distance of its center from the LiDAR origin, sqrt(x^2 + y^2) in the
LiDAR frame (KITTI LiDAR is ~0.27 m behind the camera; the bins are 20 m wide).

For a bin [lo, hi) of class `cls`:
  * GT boxes of `cls` with distance in [lo, hi) stay ground truth;
  * GT boxes of `cls` outside the bin become *ignore regions* (label OUT_OF_BIN, passed to
    repo_eval as an extra ignore class): a prediction that matches one of them is neither a TP nor
    an FP, so a correct detection of a 19.9 m car is not counted as a false positive of the 20-40 m
    bin;
  * predictions of `cls` with distance outside [lo, hi) are removed before matching (otherwise
    every bin would collect the false positives of all distances).
A prediction just outside the bin whose GT is just inside is therefore a miss in that bin; at a
20 m boundary this concerns boxes whose center error crosses the boundary, a small effect that is
reported, not corrected.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise

from experiments.lib import repo_eval as re_

OUT_OF_BIN = "OutOfDistanceBin"


def distance(box) -> float:
    return math.hypot(float(box.x), float(box.y))


def in_bin(d: float, lo: float, hi: float | None) -> bool:
    return d >= lo and (hi is None or d < hi)


def bin_label(lo: float, hi: float | None) -> str:
    return f"{lo:g}-{hi:g}" if hi is not None else f"{lo:g}+"


def bin_frames(frames: Sequence[re_.EvalFrame], lo: float, hi: float | None, cls: str = "Car") -> list[re_.EvalFrame]:
    """Copies of `frames` restricted to one distance bin for class `cls` (see the module doc)."""
    out = []
    for fr in frames:
        gt = []
        for o in fr.gt:
            if o.label == cls and o.box is not None and not in_bin(distance(o.box), lo, hi):
                o = re_.GTObject(o.box, OUT_OF_BIN, o.bbox2d, o.truncated, o.occluded)
            gt.append(o)
        preds = [p for p in fr.predictions if p.box.label != cls or in_bin(distance(p.box), lo, hi)]
        out.append(re_.EvalFrame(fr.frame_id, gt, preds, fr.calib, fr.meta))
    return out


def evaluate_bins(frames: Sequence[re_.EvalFrame], bins: Sequence[float | None], cls: str = "Car",
                  variant: dict | None = None) -> dict:
    """{bin label: DetectionEvaluator summary of `cls`} for consecutive edges, e.g. [0, 20, 40, None]."""
    variant = {**re_.REPO_DEFAULT, **(variant or {})}
    variant["extra_ignore"] = tuple(variant.get("extra_ignore", ())) + (OUT_OF_BIN,)
    res = {}
    for lo, hi in pairwise(bins):
        res[bin_label(lo, hi)] = re_.evaluate(bin_frames(frames, lo, hi, cls), variant, classes=(cls,))[cls]
    return res
