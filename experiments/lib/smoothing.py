"""Offline smoothing of tracker output (E8, ADR 0036).

`RecordingTracker` is the system's Tracker; it also records, per reported box, the detection the
track was matched with in that frame (or created from). `smooth_tracks` changes the reported boxes
of every track with one of the variants of ADR 0036 and never adds or removes boxes:
    none             the tracker output
    rts              Rauch-Tung-Striebel smoother on x, y, z, heading with the tracker's own
                     constant-velocity Kalman model (tracking.kalman.BoxKalmanFilter defaults)
    median_size      dx, dy, dz of every box = per-dimension median of the matched detections' sizes
    rts_median_size  both
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

import numpy as np

from common.boxes import BoundingBox3D
from common.geometry import normalize_angle
from tracking.kalman import BoxKalmanFilter
from tracking.tracker import Tracker

VARIANTS = ("none", "rts", "median_size", "rts_median_size")


class RecordingTracker(Tracker):
    """Tracker whose `update` output is unchanged; `measurements[k]` = {track_id: matched detection}
    for the boxes reported in frame k."""

    def reset(self) -> None:
        super().reset()
        self.measurements: list[dict[int, BoundingBox3D]] = []

    def _associate(self, predicted, detections):
        matches, unmatched_tracks, unmatched_dets = super()._associate(predicted, detections)
        self._rec = ([(self.tracks[ti].track_id, detections[di]) for ti, di in matches],
                     [detections[di] for di in unmatched_dets])
        return matches, unmatched_tracks, unmatched_dets

    def update(self, detections: list[BoundingBox3D]) -> list[BoundingBox3D]:
        first_new = self._next_id
        self._rec = ([], [])
        out = super().update(detections)
        source = dict(self._rec[0])
        for k, d in enumerate(self._rec[1]):     # new tracks get ids in the order of unmatched_dets
            source[first_new + k] = d
        self.measurements.append({b.track_id: source[b.track_id] for b in out})
        return out


def track_frames(dets: list[list], threshold: float, tracker_kwargs: dict) -> tuple[list[list], list[dict]]:
    """(reported boxes per frame, matched detection per reported box per frame)."""
    tracker = RecordingTracker(**tracker_kwargs)
    tracks = [tracker.update([d for d in f if d.score >= threshold]) for f in dets]
    return tracks, tracker.measurements


def rts_smooth(frames: list[int], z: np.ndarray) -> np.ndarray:
    """Smoothed [x, y, z, heading] at `frames` (sorted, distinct) from measurements z (n, 4).
    Every frame from frames[0] to frames[-1] is a filter step; frames without a measurement only
    predict. Heading: each measurement is unwrapped to the angle closest to the prediction; the
    state stays continuous and is normalised only in the output."""
    kf = BoxKalmanFilter(z[0])
    F, Q, R, H = kf.F, kf.Q, kf.R, kf.H
    n_state = len(kf.x)
    meas = {f: z[i] for i, f in enumerate(frames)}
    steps = range(frames[0], frames[-1] + 1)
    x, P = kf.x.copy(), kf.P.copy()           # state at the first frame = first measurement, as the tracker
    xf, Pf, xp, Pp = [x], [P], [None], [None]
    for f in steps[1:]:
        x_pred, P_pred = F @ x, F @ P @ F.T + Q
        x, P = x_pred.copy(), P_pred.copy()
        if f in meas:
            m = np.asarray(meas[f], dtype=np.float64).copy()
            m[3] = x[3] + normalize_angle(m[3] - x[3])
            S = H @ P @ H.T + R
            K = P @ H.T @ np.linalg.inv(S)
            x = x + K @ (m - H @ x)
            P = (np.eye(n_state) - K @ H) @ P
        xf.append(x)
        Pf.append(P)
        xp.append(x_pred)
        Pp.append(P_pred)
    xs = [None] * len(xf)
    xs[-1] = xf[-1]
    for k in range(len(xf) - 2, -1, -1):
        C = Pf[k] @ F.T @ np.linalg.inv(Pp[k + 1])
        xs[k] = xf[k] + C @ (xs[k + 1] - xp[k + 1])
    out = np.array([xs[f - frames[0]][:4] for f in frames])
    out[:, 3] = [normalize_angle(h) for h in out[:, 3]]
    return out


def smooth_tracks(tracks: list[list], measurements: list[dict], variant: str) -> list[list]:
    """Copies of the reported boxes per frame, smoothed per track with `variant`."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown smoothing variant {variant!r}")
    if variant == "none":
        return [list(f) for f in tracks]
    where = defaultdict(list)                  # track_id -> [(frame, index in frame)]
    for k, frame in enumerate(tracks):
        for j, b in enumerate(frame):
            where[b.track_id].append((k, j))
    out = [list(f) for f in tracks]
    for tid, pos in where.items():
        frames = [k for k, _ in pos]
        dets = [measurements[k][tid] for k in frames]
        new = {}
        if variant in ("rts", "rts_median_size"):
            sm = rts_smooth(frames, np.array([[d.x, d.y, d.z, d.heading] for d in dets]))
            for (k, j), s in zip(pos, sm, strict=True):
                new[(k, j)] = {"x": float(s[0]), "y": float(s[1]), "z": float(s[2]), "heading": float(s[3])}
        if variant in ("median_size", "rts_median_size"):
            med = np.median(np.array([[d.dx, d.dy, d.dz] for d in dets]), axis=0)
            for kj in pos:
                new.setdefault(kj, {}).update(dx=float(med[0]), dy=float(med[1]), dz=float(med[2]))
        for (k, j), fields in new.items():
            out[k][j] = replace(tracks[k][j], **fields)
    return out
