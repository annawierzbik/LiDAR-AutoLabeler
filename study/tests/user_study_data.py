"""Synthetic data of the user-study tests (docs/adr/0042): a KITTI-format tree (velodyne, calib,
label_02) for fragments without the dataset, a fragments.json for it, and dump entries of sessions.

The calibration looks forward along LiDAR x (camera z = x, camera x = -y, camera y = -z), so the
objects below (x 10-20 m) are in the camera FOV and points behind the car (x < 0) are not.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from common.boxes import BoundingBox3D

CALIB = ("P2: 721.5377 0 609.5593 44.85728 0 721.5377 172.854 0.2163791 0 0 1 0.002745884\n"
         "R_rect: 1 0 0 0 1 0 0 0 1\n"
         "Tr_velo_cam: 0 -1 0 0 0 0 -1 0 1 0 0 0\n")

# the objects of tests/e2e/fake_tracks.py, as GT (session frame i = KITTI frame start + i)
CAR = BoundingBox3D(10.0, 0.0, -1.0, 4.0, 1.8, 1.5, 0.0, "Car", 1.0)
PEDESTRIAN = BoundingBox3D(20.0, 3.0, -0.9, 0.8, 0.6, 1.7, 0.0, "Pedestrian", 1.0)
CYCLIST = BoundingBox3D(15.0, -5.0, -1.0, 1.8, 0.6, 1.7, 0.0, "Cyclist", 1.0)
VAN = BoundingBox3D(12.0, 6.0, -1.0, 5.0, 2.0, 2.0, 0.0, "Van", 1.0)


def fake_track_gt(frames: int) -> dict[int, list[tuple[int, BoundingBox3D]]]:
    """GT matching the fake detections: the Car moving +1 m per frame (track 1) in every frame, the
    Pedestrian (track 2) in frames 0-2, the hint Cyclist (track 3) in frames 2-4, a Van (an ignore
    region, track 4) in every frame."""
    from dataclasses import replace

    out = {}
    for i in range(frames):
        objs = [(1, replace(CAR, x=10.0 + i)), (4, VAN)]
        if i < 3:
            objs.append((2, PEDESTRIAN))
        if 2 <= i <= 4:
            objs.append((3, CYCLIST))
        out[i] = objs
    return out


def label_line(frame: int, track_id: int, box: BoundingBox3D, calib) -> str:
    """A KITTI tracking label line of a LiDAR box (inverse of evaluation.ground_truth.label_to_box)."""
    h, w, l = box.dz, box.dy, box.dx
    loc = calib.velo_to_cam(np.array([[box.x, box.y, box.z]]))[0] + np.array([0.0, h / 2.0, 0.0])
    rot_y = -math.pi / 2.0 - box.heading
    return (f"{frame} {track_id} {box.label} 0 0 0.0 0 0 100 100 {h:.4f} {w:.4f} {l:.4f} "
            f"{loc[0]:.4f} {loc[1]:.4f} {loc[2]:.4f} {rot_y:.6f}")


def write_kitti(root: Path, sequence: str, frames: int, gt: dict | None = None, seed: int = 0) -> Path:
    """<root>/training/{velodyne/<seq>/*.bin, calib/<seq>.txt, label_02/<seq>.txt}; points in front of
    and behind the car (x in -30..30)."""
    from ingestion.calibration import Calibration

    t = root / "training"
    (t / "calib").mkdir(parents=True, exist_ok=True)
    (t / "label_02").mkdir(parents=True, exist_ok=True)
    velo = t / "velodyne" / sequence
    velo.mkdir(parents=True, exist_ok=True)
    (t / "calib" / f"{sequence}.txt").write_text(CALIB)
    rng = np.random.default_rng(seed)
    for i in range(frames):
        pts = rng.uniform(-30, 30, (3000, 4)).astype("<f4")
        pts[:, 2] = rng.uniform(-2, 1, 3000)
        pts.tofile(velo / f"{i:06d}.bin")
    calib = Calibration.from_file(t / "calib" / f"{sequence}.txt")
    lines = [label_line(f, tid, b, calib) for f, objs in sorted((gt or {}).items()) for tid, b in objs]
    (t / "label_02" / f"{sequence}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    return root


def write_study_kitti(root: Path, frames: int = 6) -> dict:
    """Three synthetic sequences for S, F1, F2 (each a whole sequence of `frames` frames) and the
    fragments.json describing them; returns {"kitti_root", "fragments"}."""
    sequences = {"S": "0090", "F1": "0091", "F2": "0092"}
    for n, seq in enumerate(sequences.values()):
        write_kitti(root / "kitti", seq, frames, fake_track_gt(frames), seed=n)
    frag = {"model": "fake_a", "fragments": [
        {"id": fid, "sequence": seq, "start": 0, "frames": frames, "predicted_v21_ratio": 0.8 if fid == "F1" else 0.75}
        for fid, seq in sequences.items()]}
    path = root / "fragments.json"
    path.write_text(json.dumps(frag, indent=1))
    return {"kitti_root": root / "kitti", "fragments": path}


def session_entry(key: str, owner_id: int, sequence_id: int, session, model: str | None) -> dict:
    """A session as `analyze_user_study.dump` writes it."""
    from dataclasses import asdict

    return {"key": key, "owner_id": owner_id, "sequence_id": sequence_id, "model": model, "status": "open",
            "revision": session.revision, "document": session.metadata(),
            "frames": {str(f): [a.to_dict() for a in items] for f, items in session.frames.items() if items},
            "events": [asdict(e) for e in session.events]}
