"""Note: what sets KITTI tracking dev sequences 0001 and 0013 apart (low MOTA in E1). CPU only.

For every dev sequence (splits/kitti_tracking_dev_test_v2.json) from the KITTI labels (label_02) and
LiDAR scans (velodyne): class shares of the evaluated GT, distance bins, median LiDAR points per GT
box, occlusion shares; from the E1 main result (clean_666, camera FOV, threshold 0.5, match IoU 0.3)
FN / FP / IDS. No detector or tracker run.

The GT set is the one E1's tracking evaluation uses (evaluation.ground_truth.load_frame_gt): objects
of Car / Pedestrian / Cyclist with positive dimensions, one per object and frame; the per-sequence
count is checked against `gt_objects` of the E1 result.
  distance  sqrt(x^2 + y^2) of the box center in the LiDAR frame (as experiments/lib/distance_bins)
  points    LiDAR points inside the 3D box (experiments/lib/hints.points_in_box)
  occluded  KITTI label field: 0 fully visible, 1 partly, 2 largely occluded, 3 unknown

    python -m experiments.run_notes_dev_sequences [--out results/notes/dev_sequences.json]
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np

from common.boxes import BoundingBox3D
from evaluation.ground_truth import (
    EVAL_CLASSES,
    filter_to_camera_fov,
    label_to_box,
    load_frame_gt,
)
from evaluation.tracking_metrics import TrackingEvaluator
from experiments.lib.hints import points_in_box
from experiments.lib.paths import KITTI_TRACKING_ROOT, PROJECT_ROOT, SPLITS_DIR
from experiments.run_notes_ap_openpcdet import git_commit
from ingestion.calibration import Calibration
from ingestion.loader import load_point_cloud, parse_tracking_labels
from tracking.tracker import Tracker

E1_RESULT = PROJECT_ROOT / "results" / "E1" / "20261205-160436_tracking_clean_666_3115f2.json"
SPLIT = SPLITS_DIR / "kitti_tracking_dev_test_v2.json"
DEFAULT_OUT = PROJECT_ROOT / "results" / "notes" / "dev_sequences.json"
LOW = ("0001", "0013")
BINS = (("0-20", 0.0, 20.0), ("20-40", 20.0, 40.0), (">40", 40.0, math.inf))


def read_labels(path: Path) -> list[dict]:
    """label_02 lines of the evaluated classes, with truncated / occluded (columns 3 / 4)."""
    out = []
    for line in path.read_text().splitlines():
        v = line.split()
        if len(v) < 17 or v[2] not in EVAL_CLASSES:
            continue
        dims = [float(x) for x in v[10:13]]
        if min(dims) <= 0:
            continue
        out.append({"frame": int(v[0]), "track_id": int(v[1]), "type": v[2], "truncated": float(v[3]),
                    "occluded": int(v[4]), "dimensions": dims, "location": [float(x) for x in v[13:16]],
                    "rotation_y": float(v[16])})
    return out


def objects(seq: str) -> list[dict]:
    root = KITTI_TRACKING_ROOT / "training"
    calib = Calibration.from_file(root / "calib" / f"{seq}.txt")
    labels = read_labels(root / "label_02" / f"{seq}.txt")
    by_frame: dict[int, list[dict]] = {}
    for lab in labels:
        by_frame.setdefault(lab["frame"], []).append(lab)
    out = []
    for frame, labs in sorted(by_frame.items()):
        scan = root / "velodyne" / seq / f"{frame:06d}.bin"           # by frame number, not by index
        pts = load_point_cloud(scan)[:, :3] if scan.is_file() else None
        for lab in labs:
            box = label_to_box(lab, calib, lab["type"])
            n = None
            if pts is not None:
                r = math.hypot(box.dx, box.dy) / 2 + 0.5
                near = pts[(np.abs(pts[:, 0] - box.x) <= r) & (np.abs(pts[:, 1] - box.y) <= r)]
                n = int(points_in_box(near, box).sum())
            out.append({"cls": lab["type"], "track": lab["track_id"], "occluded": lab["occluded"],
                        "distance": math.hypot(box.x, box.y), "points": n})
    return out


def describe(objs: list[dict], n_frames: int | None = None) -> dict:
    n = len(objs)
    cls = Counter(o["cls"] for o in objs)
    occ = Counter(o["occluded"] for o in objs)
    pts = np.array([o["points"] for o in objs if o["points"] is not None])
    d = {"gt_objects": n, "frames": n_frames,
         "class_share": {c: cls[c] / n for c in EVAL_CLASSES},
         "class_count": {c: cls[c] for c in EVAL_CLASSES},
         "tracks": {c: len({o["track"] for o in objs if o["cls"] == c}) for c in EVAL_CLASSES},
         "distance_share": {b: sum(lo <= o["distance"] < hi for o in objs) / n for b, lo, hi in BINS},
         "distance_median_m": float(np.median([o["distance"] for o in objs])),
         "points_median": float(np.median(pts)),
         "points_without_scan": sum(o["points"] is None for o in objs),
         "points_median_by_class": {c: float(np.median([o["points"] for o in objs
                                                        if o["cls"] == c and o["points"] is not None]))
                                    for c in EVAL_CLASSES if cls[c]},
         "share_points_le_10": float((pts <= 10).mean()),
         "occluded_share": {str(k): occ[k] / n for k in (0, 1, 2, 3)},
         "occluded_ge1_share": sum(occ[k] for k in (1, 2, 3)) / n}
    return d


def errors(t: dict) -> dict:
    g = t["gt_objects"]
    return {"MOTA": t["MOTA"], "FN": t["false_negatives"], "FP": t["false_positives"], "IDS": t["id_switches"],
            "FN_per_gt": t["false_negatives"] / g, "FP_per_gt": t["false_positives"] / g,
            "IDS_per_gt": t["id_switches"] / g, "recall": t["recall"], "precision": t["precision"],
            "gt_objects_e1": g, "frames": t["frames"]}


CACHE = PROJECT_ROOT.parent / "LiDAR-AutoLabeler-exp" / "results" / "E1" / "cache" / "clean_666" / "fov_camera"


def alignment_check(seq: str, tracker_params: dict, threshold: float = 0.5, match_iou: float = 0.3) -> dict:
    """E1 paired the i-th scan with the labels of frame i (experiments/lib/tracking_eval.evaluate_sequence
    before ADR 0043: `labels.get(i)` over SequenceLoader indices). Where scans are missing (0001: 177-180) every later
    scan meets the labels of a frame 4 steps earlier. Re-scores the cached E1 detections twice with the
    same tracker (E1's recorded parameters; the default max_age changed in ADR 0037) and evaluator: by
    index (must reproduce E1) and by the scan's frame number."""
    data = json.loads((CACHE / f"{seq}.json").read_text())
    dets = [[BoundingBox3D(**b) for b in frame] for frame in data["frames"]]
    root = KITTI_TRACKING_ROOT / "training"
    calib = Calibration.from_file(root / "calib" / f"{seq}.txt")
    labels = parse_tracking_labels(root / "label_02" / f"{seq}.txt")
    ids = [int(p.stem) for p in sorted((root / "velodyne" / seq).glob("*.bin"))]

    def score(label_frames) -> dict:
        # the pairing is spelled out here: evaluate_sequence pairs by frame number since ADR 0043
        ev, tracker = TrackingEvaluator(match_iou=match_iou), Tracker(**tracker_params)
        for fid, frame in zip(label_frames, dets, strict=True):
            gt, ignore = load_frame_gt(labels.get(fid, []), calib)
            ev.update(gt, ignore, filter_to_camera_fov(tracker.update([d for d in frame if d.score >= threshold]),
                                                       calib))
        return ev.summary()

    by_index, by_frame = score(range(len(dets))), score(ids)
    missing = sorted(set(range(ids[-1] + 1)) - set(ids))
    keys = ("MOTA", "recall", "precision", "false_negatives", "false_positives", "id_switches", "gt_objects")
    return {"sequence": seq, "missing_scans": missing, "scans": len(ids),
            "first_shifted_index": missing[0] if missing else None,
            "by_index_as_e1": {k: by_index[k] for k in keys}, "by_frame_number": {k: by_frame[k] for k in keys},
            "gt_objects_without_scan": sum(len(load_frame_gt(labels.get(f, []), calib)[0]) for f in missing),
            "note": "by_frame_number: the tracker sees the gap as one step; GT of frames without a scan is not scored"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()
    t0 = time.perf_counter()
    dev = json.loads(SPLIT.read_text())["dev"]
    e1 = json.loads(E1_RESULT.read_text())["metrics"]["per_sequence"]
    per_seq, rest_objs, rest_trk = {}, [], Counter()
    for seq in dev:
        objs = objects(seq)
        trk = e1[seq]["tracking"]
        if len(objs) != trk["gt_objects"]:
            raise ValueError(f"{seq}: {len(objs)} GT objects here, {trk['gt_objects']} in E1")
        per_seq[seq] = {**describe(objs, trk["frames"]), "e1": errors(trk)}
        if seq not in LOW:
            rest_objs += [{**o, "track": (seq, o["track"])} for o in objs]
            for k in ("gt_objects", "false_negatives", "false_positives", "id_switches", "frames", "num_matches"):
                rest_trk[k] += trk[k]
        print(f"{seq}: {len(objs)} GT, MOTA {100 * trk['MOTA']:.1f} %, points median {per_seq[seq]['points_median']:.0f}")
    g = rest_trk["gt_objects"]
    rest_e1 = {"MOTA": 1 - (rest_trk["false_negatives"] + rest_trk["false_positives"] + rest_trk["id_switches"]) / g,
               "FN": rest_trk["false_negatives"], "FP": rest_trk["false_positives"], "IDS": rest_trk["id_switches"],
               "FN_per_gt": rest_trk["false_negatives"] / g, "FP_per_gt": rest_trk["false_positives"] / g,
               "IDS_per_gt": rest_trk["id_switches"] / g, "recall": rest_trk["num_matches"] / g,
               "precision": rest_trk["num_matches"] / (rest_trk["num_matches"] + rest_trk["false_positives"]),
               "gt_objects_e1": g, "frames": rest_trk["frames"]}
    rest = {**describe(rest_objs, rest_trk["frames"]), "e1": rest_e1,
            "sequences": [s for s in dev if s not in LOW], "pooled": "counts summed, medians over all objects"}

    out = {"note": "KITTI tracking dev sequences: GT composition and E1 error breakdown",
           "created": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "git_commit": git_commit(),
           "split": str(SPLIT.relative_to(PROJECT_ROOT)), "e1_result": str(E1_RESULT.relative_to(PROJECT_ROOT)),
           "low_mota": list(LOW), "per_sequence": per_seq, "other_dev_pooled": rest,
           "alignment_check_0001": alignment_check("0001", json.loads(E1_RESULT.read_text())["metrics"]["tracker_params"]),
           "seconds": time.perf_counter() - t0}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    with open(args.out.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sequence", "frames", "gt_objects", "car", "pedestrian", "cyclist", "d_0_20", "d_20_40", "d_gt40",
                    "points_median", "occluded_0", "occluded_1", "occluded_2", "occluded_3", "mota", "fn", "fp", "ids",
                    "fn_per_gt", "fp_per_gt", "ids_per_gt"])
        for name, d in [*per_seq.items(), ("other_dev_pooled", rest)]:
            e = d["e1"]
            w.writerow([name, d["frames"], d["gt_objects"], *(round(d["class_share"][c], 4) for c in EVAL_CLASSES),
                        *(round(d["distance_share"][b], 4) for b, _, _ in BINS), d["points_median"],
                        *(round(d["occluded_share"][str(k)], 4) for k in range(4)), round(e["MOTA"], 4),
                        e["FN"], e["FP"], e["IDS"], round(e["FN_per_gt"], 4), round(e["FP_per_gt"], 4),
                        round(e["IDS_per_gt"], 4)])
    print(f"result: {args.out}")


if __name__ == "__main__":
    main()
