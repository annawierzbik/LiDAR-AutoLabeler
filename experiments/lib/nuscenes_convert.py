"""nuScenes LIDAR_TOP -> the KITTI tracking layout the pipeline reads (E6, E7; ADR 0035).

Pure functions, no nuscenes-devkit import (the devkit side is experiments/run_convert_nuscenes.py),
so they are tested without the data.

Frames
    nuScenes LiDAR    x right, y forward, z up, origin at the sensor
    nuScenes ego      x forward, y left, z up, origin on the ground below the rear axle
    KITTI LiDAR       x forward, y left, z up, origin at the sensor (what the detectors expect)
The points are rotated by the LiDAR's calibrated rotation into ego axes; the origin stays at the
sensor. That is a change of axes, not a domain alignment, and is applied to both variants:
    raw       intensity as stored (0..255), sensor at its own height above the ground
    aligned   intensity / 255 (KITTI 0..1) and z shifted so that the ground lies where it lies for
              the KITTI Velodyne (sensor height KITTI_SENSOR_HEIGHT); the GT boxes get the same shift
GT boxes are written as KITTI label_02 lines through a virtual camera at the sensor origin
(camera x right, y down, z forward, no rotation otherwise), so evaluation.ground_truth.label_to_box
gives back exactly the box in the converted LiDAR frame.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from common.boxes import BoundingBox3D

# Velodyne mounting height of the KITTI recording car (Geiger et al. 2013); the same value as
# verification.controller.GROUND_Z.
KITTI_SENSOR_HEIGHT = 1.73
NUSCENES_INTENSITY_MAX = 255.0
VARIANTS = ("raw", "aligned")

# KITTI LiDAR -> virtual camera at the same origin: x_cam = -y, y_cam = -z, z_cam = x
TR_VELO_TO_CAM = np.array([[0.0, -1.0, 0.0, 0.0],
                           [0.0, 0.0, -1.0, 0.0],
                           [1.0, 0.0, 0.0, 0.0]])

# nuScenes category (+ attribute) -> KITTI type. EVAL types are evaluated; the others become ignore
# regions (a detection on them is not a false positive); categories not listed are dropped.
CATEGORY_TO_KITTI = {
    "vehicle.car": "Car",
    "human.pedestrian.adult": "Pedestrian",
    "human.pedestrian.child": "Pedestrian",
    "human.pedestrian.construction_worker": "Pedestrian",
    "human.pedestrian.police_officer": "Pedestrian",
    "vehicle.bicycle": "Cyclist",            # only with attribute cycle.with_rider, else Misc
    "vehicle.truck": "Truck",
    "vehicle.bus.bendy": "Truck",
    "vehicle.bus.rigid": "Truck",
    "vehicle.trailer": "Truck",
    "vehicle.construction": "Truck",
    "vehicle.emergency.ambulance": "Van",
    "vehicle.emergency.police": "Van",       # police cars and motorcycles: ignore, not Car
    "vehicle.motorcycle": "Misc",
    "human.pedestrian.personal_mobility": "Misc",
    "human.pedestrian.wheelchair": "Misc",
    "human.pedestrian.stroller": "Misc",
}
RIDER_ATTRIBUTE = "cycle.with_rider"


def kitti_type(category: str, attributes: list[str], num_lidar_pts: int) -> str | None:
    """KITTI type of one nuScenes annotation; None = not written. A box without LiDAR points cannot
    be detected from the point cloud and becomes an ignore region (Misc), as nuScenes' own
    tracking evaluation drops such boxes."""
    typ = CATEGORY_TO_KITTI.get(category)
    if typ is None:
        return None
    if typ == "Cyclist" and RIDER_ATTRIBUTE not in attributes:
        typ = "Misc"
    if num_lidar_pts <= 0 and typ in ("Car", "Pedestrian", "Cyclist"):
        typ = "Misc"
    return typ


def quaternion_to_matrix(q) -> np.ndarray:
    """(w, x, y, z) -> 3x3 rotation matrix."""
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def z_shift(variant: str, sensor_height: float) -> float:
    """What is added to z (points and boxes) in a variant."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r} (use one of {VARIANTS})")
    return sensor_height - KITTI_SENSOR_HEIGHT if variant == "aligned" else 0.0


def convert_points(points: np.ndarray, rotation: np.ndarray, variant: str, sensor_height: float) -> np.ndarray:
    """nuScenes LiDAR points (N, >=4: x, y, z, intensity[, ring]) -> float32 (N, 4) in the KITTI
    LiDAR frame of the variant."""
    pts = np.asarray(points, dtype=np.float64)
    xyz = pts[:, :3] @ np.asarray(rotation, dtype=np.float64).T
    xyz[:, 2] += z_shift(variant, sensor_height)
    intensity = pts[:, 3] / NUSCENES_INTENSITY_MAX if variant == "aligned" else pts[:, 3]
    return np.column_stack([xyz, intensity]).astype(np.float32)


def convert_box(center, wlh, orientation, rotation: np.ndarray, variant: str, sensor_height: float,
                label: str, track_id: int) -> BoundingBox3D:
    """A nuScenes box in the LiDAR frame (center, (w, l, h), orientation as a 3x3 matrix or a
    (w, x, y, z) quaternion) -> BoundingBox3D in the KITTI LiDAR frame of the variant."""
    rot = np.asarray(rotation, dtype=np.float64)
    o = np.asarray(orientation, dtype=np.float64)
    o = quaternion_to_matrix(o) if o.shape == (4,) else o
    c = rot @ np.asarray(center, dtype=np.float64)
    forward = rot @ o[:, 0]                         # the box's length axis
    w, l, h = (float(v) for v in wlh)
    return BoundingBox3D(x=float(c[0]), y=float(c[1]), z=float(c[2] + z_shift(variant, sensor_height)),
                         dx=l, dy=w, dz=h, heading=float(math.atan2(forward[1], forward[0])),
                         label=label, score=1.0, track_id=int(track_id))


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def label_line(frame: int, box: BoundingBox3D) -> str:
    """KITTI label_02 line of a box (the inverse of evaluation.ground_truth.label_to_box with the
    calibration of calib_text). No image: truncated 0, occluded 0, alpha -10, bbox -1."""
    x_c, y_c, z_c = (TR_VELO_TO_CAM[:, :3] @ np.array([box.x, box.y, box.z]))
    y_bottom = y_c + box.dz / 2.0                   # geometric center -> bottom center (y down)
    ry = _wrap(-math.pi / 2.0 - box.heading)
    return (f"{frame} {box.track_id} {box.label} 0 0 -10 -1 -1 -1 -1 "
            f"{box.dz:.6f} {box.dy:.6f} {box.dx:.6f} {x_c:.6f} {y_bottom:.6f} {z_c:.6f} {ry:.6f}")


def calib_text(intrinsic=None) -> str:
    """KITTI tracking calibration of the virtual camera. P2 holds the CAM_FRONT intrinsics only
    because the file format needs a projection; it is not a model of the real camera (which sits
    elsewhere), so the "camera" FOV mode and Calibration.in_image_fov are not valid on these
    sequences (ADR 0035)."""
    k = np.eye(3) if intrinsic is None else np.asarray(intrinsic, dtype=np.float64)
    p2 = np.hstack([k, np.zeros((3, 1))])
    fmt = lambda m: " ".join(f"{v:.12e}" for v in np.asarray(m).ravel())
    return (f"P2: {fmt(p2)}\nR_rect {fmt(np.eye(3))}\nTr_velo_cam {fmt(TR_VELO_TO_CAM)}\n")


def select_10hz(is_key: list[bool]) -> tuple[list[int], dict]:
    """Indices of the LIDAR_TOP sweep chain (~20 Hz) kept for a ~10 Hz sequence: every other sweep,
    on the parity that contains every keyframe. If the keyframes do not share one parity, the
    stride-2 grid is restarted at each keyframe (the step before a keyframe is then 1 or 3 sweeps);
    the returned info says how often. Keyframes are always kept."""
    keys = [i for i, k in enumerate(is_key) if k]
    if not keys:
        raise ValueError("no keyframe in the sweep chain")
    n = len(is_key)
    parity_ok = len({k % 2 for k in keys}) == 1
    if parity_ok:
        idx = list(range(keys[0] % 2, n, 2))
    else:
        sel = set(range(keys[0], -1, -2))
        for a, b in itertools.pairwise(keys):
            sel.update(range(a, b, 2))
        sel.update(range(keys[-1], n, 2))
        idx = sorted(sel)
    steps = np.diff(idx)
    return idx, {"parity_consistent": parity_ok, "n_sweeps": n, "n_frames": len(idx), "n_keyframes": len(keys),
                 "n_steps_not_2_sweeps": int(np.sum(steps != 2))}
