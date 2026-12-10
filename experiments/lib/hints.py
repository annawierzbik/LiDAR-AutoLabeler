"""E10: hints for objects the system missed (ADR 0039). Analysis only: a hint is a point with a
suggested class, never a box, never exported; nothing here is used by the application.

Pure functions, numpy / scipy only:
* ground removal (RANSAC plane), DBSCAN with a radius that grows with distance, minimum-area box of a
  cluster, class from size, temporal consistency of clusters;
* points inside a box; one-to-one matching of hints to missed objects by BEV center distance.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError, cKDTree

from common.boxes import BoundingBox3D
from tracking.tracker import DEFAULT_MAX_CENTER_DISTANCE

TOLERANCE = dict(DEFAULT_MAX_CENTER_DISTANCE)          # hit tolerance per GT class, metres in BEV


@dataclass(frozen=True)
class Hint:
    x: float
    y: float
    z: float
    label: str                      # suggested class
    source: str                     # "A" (detection below the threshold) or "B" (cluster)
    box: BoundingBox3D | None = None  # A: the detection; B: the box fitted to the cluster (not exported)
    score: float | None = None


# --------------------------------------------------------------------------- geometry

def bev_distance(ax: float, ay: float, bx: float, by: float) -> float:
    return math.hypot(ax - bx, ay - by)


def points_in_box(points: np.ndarray, box: BoundingBox3D) -> np.ndarray:
    """Boolean mask of the points (N, >=3) inside the box (rotation about z only)."""
    p = np.asarray(points)[:, :3] - np.array([box.x, box.y, box.z])
    c, s = math.cos(box.heading), math.sin(box.heading)
    lx = p[:, 0] * c + p[:, 1] * s
    ly = -p[:, 0] * s + p[:, 1] * c
    return (np.abs(lx) <= box.dx / 2) & (np.abs(ly) <= box.dy / 2) & (np.abs(p[:, 2]) <= box.dz / 2)


def points_in_box_bev(points: np.ndarray, box: BoundingBox3D) -> np.ndarray:
    p = np.asarray(points)[:, :2] - np.array([box.x, box.y])
    c, s = math.cos(box.heading), math.sin(box.heading)
    return (np.abs(p[:, 0] * c + p[:, 1] * s) <= box.dx / 2) & (np.abs(-p[:, 0] * s + p[:, 1] * c) <= box.dy / 2)


# --------------------------------------------------------------------------- ground

@dataclass(frozen=True)
class GroundParams:
    candidate_max_z: float = -1.0      # LiDAR frame, KITTI sensor 1.73 m above the road
    fit_range: float = 40.0            # horizontal distance of the points used for the fit
    iterations: int = 200
    inlier_distance: float = 0.15
    max_tilt_deg: float = 15.0
    min_height: float = 0.3            # points lower than this above the plane are ground
    max_height: float = 3.0            # points higher than this above the plane are dropped (overhead)
    fallback_z: float = -1.73          # plane z = const when RANSAC finds no admissible plane


def fit_ground(points: np.ndarray, p: GroundParams, seed: int = 0) -> tuple[np.ndarray, bool]:
    """Plane (a, b, c, d) with a x + b y + c z + d = 0, c > 0, unit normal; (plane, fitted?)."""
    xyz = points[:, :3]
    r = np.hypot(xyz[:, 0], xyz[:, 1])
    cand = xyz[(xyz[:, 2] < p.candidate_max_z) & (r <= p.fit_range)]
    fallback = np.array([0.0, 0.0, 1.0, -p.fallback_z])
    if len(cand) < 3:
        return fallback, False
    rng = np.random.default_rng(seed)
    cos_tilt = math.cos(math.radians(p.max_tilt_deg))
    best, best_n = None, 0
    for _ in range(p.iterations):
        a, b, c = cand[rng.choice(len(cand), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n = n / norm
        if n[2] < 0:
            n = -n
        if n[2] < cos_tilt:
            continue
        d = -float(n @ a)
        k = int((np.abs(cand @ n + d) <= p.inlier_distance).sum())
        if k > best_n:
            best, best_n = np.array([*n, d]), k
    return (best, True) if best is not None else (fallback, False)


def height_above(points: np.ndarray, plane: np.ndarray) -> np.ndarray:
    return points[:, :3] @ plane[:3] + plane[3]


# --------------------------------------------------------------------------- clustering

@dataclass(frozen=True)
class ClusterParams:
    eps_min: float          # metres
    eps_per_m: float        # eps(r) = max(eps_min, eps_per_m * r), r = horizontal distance
    min_samples: int        # neighbours (the point included) to be a core point


def dbscan_range(points: np.ndarray, p: ClusterParams) -> np.ndarray:
    """DBSCAN in 3D where the radius of a pair is eps(max(r_i, r_j)): labels (-1 = noise)."""
    n = len(points)
    if n == 0:
        return np.zeros(0, dtype=int)
    xyz = points[:, :3]
    eps = np.maximum(p.eps_min, p.eps_per_m * np.hypot(xyz[:, 0], xyz[:, 1]))
    tree = cKDTree(xyz)
    nb = tree.query_ball_point(xyz, r=eps)          # j within eps_i of i; the union is symmetric max
    rows = np.repeat(np.arange(n), [len(x) for x in nb])
    cols = np.concatenate([np.asarray(x, dtype=int) for x in nb])
    adj = coo_matrix((np.ones(len(rows), dtype=bool), (rows, cols)), shape=(n, n)).tocsr()
    adj = (adj + adj.T).tocsr()
    adj.data[:] = True
    degree = np.diff(adj.indptr)                    # includes the point itself
    core = degree >= p.min_samples
    labels = np.full(n, -1, dtype=int)
    if not core.any():
        return labels
    core_idx = np.flatnonzero(core)
    sub = adj[core_idx][:, core_idx]
    _, comp = connected_components(sub, directed=False)
    labels[core_idx] = comp
    border = np.flatnonzero(~core)
    if len(border):
        b_adj = adj[border][:, core_idx].tocsr()
        for k, i in enumerate(border):                 # border point -> cluster of its first core neighbour
            s, e = b_adj.indptr[k], b_adj.indptr[k + 1]
            if e > s:
                labels[i] = comp[b_adj.indices[s]]
    return labels


def min_area_rect(xy: np.ndarray) -> tuple[float, float, float, float, float]:
    """(cx, cy, length, width, heading) of the minimum-area rectangle; length >= width, heading along
    the length."""
    if len(xy) == 1:
        return float(xy[0, 0]), float(xy[0, 1]), 0.0, 0.0, 0.0
    try:
        hull = xy[ConvexHull(xy).vertices]
    except (QhullError, ValueError):
        hull = xy                                      # collinear points
    best = None
    for i in range(len(hull)):
        e = hull[(i + 1) % len(hull)] - hull[i]
        if not e.any():
            continue
        ang = math.atan2(e[1], e[0])
        c, s = math.cos(ang), math.sin(ang)
        rot = hull @ np.array([[c, -s], [s, c]])       # coordinates along / across the edge
        lo, hi = rot.min(axis=0), rot.max(axis=0)
        area = float(np.prod(hi - lo))
        if best is None or area < best[0]:
            best = (area, ang, lo, hi)
    if best is None:
        return float(xy[0, 0]), float(xy[0, 1]), 0.0, 0.0, 0.0
    _, ang, lo, hi = best
    c, s = math.cos(ang), math.sin(ang)
    mid = (lo + hi) / 2
    cx, cy = mid[0] * c - mid[1] * s, mid[0] * s + mid[1] * c
    a, b = hi - lo
    if a >= b:
        return cx, cy, float(a), float(b), ang
    return cx, cy, float(b), float(a), ang + math.pi / 2


@dataclass(frozen=True)
class SizeRules:
    """Class from the size of a cluster (l >= w in BEV, h = top above the ground)."""
    min_height: float = 0.5
    max_height: float = 2.6
    ped_max_l: float = 1.2
    ped_max_w: float = 1.2
    ped_min_h: float = 1.0
    cyc_max_l: float = 2.2
    cyc_max_w: float = 1.0
    cyc_min_h: float = 1.0
    car_max_l: float = 6.0
    car_max_w: float = 2.5
    car_min_h: float = 0.8
    car_max_h: float = 2.2


def class_from_size(length: float, width: float, height: float, r: SizeRules) -> str | None:
    if not r.min_height <= height <= r.max_height:
        return None
    if length <= r.ped_max_l and width <= r.ped_max_w:
        return "Pedestrian" if height >= r.ped_min_h else None
    if length <= r.cyc_max_l and width <= r.cyc_max_w:
        return "Cyclist" if height >= r.cyc_min_h else None
    if length <= r.car_max_l and width <= r.car_max_w and r.car_min_h <= height <= r.car_max_h:
        return "Car"
    return None


@dataclass(frozen=True)
class Cluster:
    box: BoundingBox3D             # fitted: min-area rectangle, from the ground to the top
    label: str
    n_points: int
    members: np.ndarray            # indices into the points given to make_clusters


def make_clusters(points: np.ndarray, plane: np.ndarray, labels: np.ndarray, rules: SizeRules) -> list[Cluster]:
    out = []
    for k in np.unique(labels[labels >= 0]):
        idx = np.flatnonzero(labels == k)
        pts = points[idx, :3]
        cx, cy, length, width, heading = min_area_rect(pts[:, :2])
        a, b, c, d = plane
        ground_z = -(a * cx + b * cy + d) / c
        top = float(pts[:, 2].max())
        height = top - ground_z
        label = class_from_size(length, width, height, rules)
        if label is None:
            continue
        box = BoundingBox3D(x=cx, y=cy, z=(top + ground_z) / 2, dx=max(length, 0.05), dy=max(width, 0.05),
                            dz=max(height, 0.05), heading=heading, label=label)
        out.append(Cluster(box=box, label=label, n_points=len(idx), members=idx))
    return out


def temporally_consistent(frames: list[list[Cluster]], radius: float) -> list[list[bool]]:
    """Per frame and cluster: present in >= 2 of the 3 frames t-1, t, t+1, i.e. a cluster of t-1 or of
    t+1 within `radius` (BEV centers, no ego-motion compensation). A missing neighbour (sequence end)
    counts as absent."""
    centers = [np.array([[c.box.x, c.box.y] for c in f]).reshape(-1, 2) for f in frames]
    trees = [cKDTree(c) if len(c) else None for c in centers]
    out = []
    for t, cs in enumerate(centers):
        keep = np.zeros(len(cs), dtype=bool)
        for u in (t - 1, t + 1):
            if 0 <= u < len(frames) and trees[u] is not None and len(cs):
                d, _ = trees[u].query(cs, k=1)
                keep |= d <= radius
        out.append(keep.tolist())
    return out


# --------------------------------------------------------------------------- matching

def match_hints(hints: list[Hint], missed: list[BoundingBox3D]) -> dict[int, int]:
    """{hint index: missed index}: pairs with BEV center distance <= TOLERANCE[missed class], one-to-one,
    greedy by increasing distance (ties: lower hint index, then lower object index)."""
    pairs = []
    for i, h in enumerate(hints):
        for j, g in enumerate(missed):
            d = bev_distance(h.x, h.y, g.x, g.y)
            if d <= TOLERANCE[g.label]:
                pairs.append((d, i, j))
    out, used = {}, set()
    for _, i, j in sorted(pairs):
        if i not in out and j not in used:
            out[i] = j
            used.add(j)
    return out


def dedup_union(a: list[Hint], b: list[Hint]) -> list[Hint]:
    """A + B: every A hint; a B hint is dropped when an A hint lies within the tolerance of either
    hint's class (the larger of the two)."""
    kept = list(a)
    for h in b:
        if not any(bev_distance(h.x, h.y, k.x, k.y) <= max(TOLERANCE[h.label], TOLERANCE[k.label]) for k in a):
            kept.append(h)
    return kept
