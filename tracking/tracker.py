"""Multi-object tracker: Kalman prediction + Hungarian assignment on 3D IoU.

    tracker = Tracker()
    for frame in sequence:
        boxes = detector.predict(frame)
        tracked = tracker.update(boxes)      # same boxes, with stable track_id set

Options for the E2 ablations (ADR 0030); the defaults are the system's behaviour:
    association    "iou_3d" (default) | "bev_iou" | "center_distance"
    size_ema       True (default): box size = EMA of the matched detections (alpha DIM_ALPHA);
                   False: the size of the last matched detection
    motion_model   "constant_velocity" (default) | "static" (the Kalman filter predicts no motion:
                   the state transition is the identity, so a track is searched where it was last)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from common.boxes import BoundingBox3D
from common.geometry import bev_iou, iou_matrix
from tracking.kalman import BoxKalmanFilter

ASSOCIATIONS = ("iou_3d", "bev_iou", "center_distance")
MOTION_MODELS = ("constant_velocity", "static")
DIM_ALPHA = 0.3   # weight of the new detection in the box-size EMA
# max centre distance (m, in the ground plane) for "center_distance"; chosen, not tuned:
# about half a car length, a pedestrian's width + step, a cyclist in between
DEFAULT_MAX_CENTER_DISTANCE = {"Car": 2.0, "Pedestrian": 1.0, "Cyclist": 1.5}
_FORBIDDEN = 1e6  # cost of a pair that may not match (other class or too far)


def bev_iou_matrix(boxes_a, boxes_b) -> np.ndarray:
    """(len(a), len(b)) matrix of BEV IoU, with the same cheap reject as common.geometry.iou_matrix."""
    m = np.zeros((len(boxes_a), len(boxes_b)))
    for i, a in enumerate(boxes_a):
        for j, b in enumerate(boxes_b):
            if np.linalg.norm(a.center[:2] - b.center[:2]) > (math.hypot(a.dx, a.dy) + math.hypot(b.dx, b.dy)) / 2:
                continue
            m[i, j] = bev_iou(a, b)
    return m


def center_distance_matrix(boxes_a, boxes_b) -> np.ndarray:
    """(len(a), len(b)) matrix of centre distances in the ground plane (x, y)."""
    if not boxes_a or not boxes_b:
        return np.zeros((len(boxes_a), len(boxes_b)))
    ca = np.array([b.center[:2] for b in boxes_a])
    cb = np.array([b.center[:2] for b in boxes_b])
    return np.linalg.norm(ca[:, None, :] - cb[None, :, :], axis=2)


@dataclass
class Track:
    track_id: int
    label: str
    kf: BoxKalmanFilter
    dims: np.ndarray  # smoothed (dx, dy, dz)
    score: float
    hits: int = 1
    misses: int = 0  # consecutive frames without a match

    @classmethod
    def from_box(cls, box: BoundingBox3D, track_id: int) -> Track:
        return cls(
            track_id=track_id,
            label=box.label,
            kf=BoxKalmanFilter(np.array([box.x, box.y, box.z, box.heading])),
            dims=box.dimensions.copy(),
            score=box.score,
        )

    def to_box(self) -> BoundingBox3D:
        x, y, z = self.kf.position
        dx, dy, dz = self.dims
        return BoundingBox3D(
            x=float(x), y=float(y), z=float(z),
            dx=float(dx), dy=float(dy), dz=float(dz),
            heading=self.kf.heading,
            label=self.label,
            score=float(min(max(self.score, 0.0), 1.0)),
            track_id=self.track_id,
        )

    def predict(self) -> BoundingBox3D:
        self.kf.predict()
        return self.to_box()

    def update(self, box: BoundingBox3D, dim_alpha: float = DIM_ALPHA, size_ema: bool = True) -> None:
        self.kf.update(np.array([box.x, box.y, box.z, box.heading]))
        if size_ema:
            self.dims = (1 - dim_alpha) * self.dims + dim_alpha * box.dimensions
        else:
            self.dims = box.dimensions.copy()
        self.score = box.score
        self.hits += 1
        self.misses = 0


class Tracker:
    def __init__(
        self,
        iou_threshold: float = 0.1,
        max_age: int = 5,
        min_hits: int = 3,
        association: str = "iou_3d",
        max_center_distance: dict[str, float] | None = None,
        size_ema: bool = True,
        motion_model: str = "constant_velocity",
    ) -> None:
        """
        iou_threshold: minimum IoU (3D or BEV, see `association`) between a prediction and a
                       detection to match.
        max_age:       frames a track survives without detections before deletion
                       (default 5 since docs/adr/0037; 3 before).
        min_hits:      detections needed before a track is reported (filters
                       one-frame false positives). During the first `min_hits`
                       frames of the sequence all tracks are reported.
        association:   "iou_3d" | "bev_iou" (maximise total IoU, match if >= iou_threshold) |
                       "center_distance" (minimise total distance, match if <= the class's
                       max_center_distance; iou_threshold is not used).
        max_center_distance: metres per class for "center_distance"
                       (default DEFAULT_MAX_CENTER_DISTANCE; a class missing there cannot match).
        size_ema:      smooth the box size over matched detections (True) or take the last one.
        motion_model:  "constant_velocity" | "static".
        """
        if association not in ASSOCIATIONS:
            raise ValueError(f"association must be one of {ASSOCIATIONS}, not {association!r}")
        if motion_model not in MOTION_MODELS:
            raise ValueError(f"motion_model must be one of {MOTION_MODELS}, not {motion_model!r}")
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.association = association
        self.max_center_distance = dict(DEFAULT_MAX_CENTER_DISTANCE if max_center_distance is None
                                        else max_center_distance)
        self.size_ema = size_ema
        self.motion_model = motion_model
        self.reset()

    def reset(self) -> None:
        self.tracks: list[Track] = []
        self._next_id = 0
        self.frame_count = 0

    def update(self, detections: list[BoundingBox3D]) -> list[BoundingBox3D]:
        """Process one frame; returns confirmed boxes with `track_id` set."""
        self.frame_count += 1

        # 1. predict all existing tracks to the current frame
        predicted = [t.predict() for t in self.tracks]

        # 2. associate (only boxes of the same class may match)
        matches, unmatched_tracks, unmatched_dets = self._associate(predicted, detections)

        # 3. update matched, age unmatched, create new
        for ti, di in matches:
            self.tracks[ti].update(detections[di], size_ema=self.size_ema)
        for ti in unmatched_tracks:
            self.tracks[ti].misses += 1
        for di in unmatched_dets:
            track = Track.from_box(detections[di], self._next_id)
            if self.motion_model == "static":
                track.kf.F = np.eye(len(track.kf.x))      # no motion: x_{k+1|k} = x_k
            self.tracks.append(track)
            self._next_id += 1

        # 4. drop dead tracks
        self.tracks = [t for t in self.tracks if t.misses <= self.max_age]

        # 5. report tracks that were matched this frame and are confirmed
        out = []
        for t in self.tracks:
            confirmed = t.hits >= self.min_hits or self.frame_count <= self.min_hits
            if t.misses == 0 and confirmed:
                out.append(t.to_box())
        return out

    def _associate(self, predicted, detections):
        if not predicted or not detections:
            return [], list(range(len(predicted))), list(range(len(detections)))
        if self.association == "center_distance":
            return self._associate_by_distance(predicted, detections)

        iou = (iou_matrix if self.association == "iou_3d" else bev_iou_matrix)(predicted, detections)
        for i, t in enumerate(self.tracks):  # forbid cross-class matches
            for j, d in enumerate(detections):
                if t.label != d.label:
                    iou[i, j] = 0.0

        rows, cols = linear_sum_assignment(-iou)  # maximise total IoU
        matches, matched_t, matched_d = [], set(), set()
        for r, c in zip(rows, cols, strict=True):
            if iou[r, c] >= self.iou_threshold:
                matches.append((r, c))
                matched_t.add(r)
                matched_d.add(c)

        unmatched_tracks = [i for i in range(len(predicted)) if i not in matched_t]
        unmatched_dets = [j for j in range(len(detections)) if j not in matched_d]
        return matches, unmatched_tracks, unmatched_dets

    def _associate_by_distance(self, predicted, detections):
        dist = center_distance_matrix(predicted, detections)
        allowed = np.zeros(dist.shape, dtype=bool)
        for i, t in enumerate(self.tracks):
            limit = self.max_center_distance.get(t.label)
            if limit is None:
                continue
            for j, d in enumerate(detections):
                allowed[i, j] = t.label == d.label and dist[i, j] <= limit
        cost = np.where(allowed, dist, _FORBIDDEN)
        rows, cols = linear_sum_assignment(cost)            # minimise total distance
        matches = [(r, c) for r, c in zip(rows, cols, strict=True) if allowed[r, c]]
        matched_t, matched_d = {r for r, _ in matches}, {c for _, c in matches}
        unmatched_tracks = [i for i in range(len(predicted)) if i not in matched_t]
        unmatched_dets = [j for j in range(len(detections)) if j not in matched_d]
        return matches, unmatched_tracks, unmatched_dets