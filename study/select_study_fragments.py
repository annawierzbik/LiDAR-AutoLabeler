"""Choose the fragments of the user study (docs/adr/0042, section 3) from the KITTI tracking test
sequences of split v2, under the study's conditions, and write

    results/ADR0042/fragment_selection.json   conditions, criterion, every window, the choice
    study/docs/fragments.json            the chosen fragments (read by setup / analysis)

    python -m study.select_study_fragments --detections <dir>     # GPU only for missing detections

Study conditions: the points of each frame cropped to the camera FOV (as the fragment folders are
written), the study model at its hint_min_score on a folder without calibration (the detector's
azimuth crop), PyTorch's default cuDNN as the application runs it; tracker 0.6 / 3 / 5 restarted at
the window start; the tool's initial gap filling; effort v2.1 with unit weights.
`--detections` keeps the detections per sequence (<seq>.json); missing ones are computed (GPU).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics
import subprocess
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL = "pointpillars_clean"
STEP = 5                                  # window starts every 5 frames
S_LENGTH = 20
F_LENGTHS = range(20, 26)                 # 20-25 frames (user decision of 2026-12-13)
F_KEYS = (30, 40)                         # manual key boxes (v2.1) of a task fragment, inclusive
TYPICAL = 0.5                             # |window mean - sequence median| objects per frame
S_MIN_CAR_TRACKS, S_MIN_PED_TRACKS = 3, 1
SYSTEM_THRESHOLD, MIN_HITS, MAX_AGE = 0.6, 3, 5
COLUMNS = ("seq", "L", "start", "boxes", "car", "ped", "cyc", "car_tracks", "ped_tracks", "tracks",
           "hints_per_frame", "v21_ratio", "v21_cost", "manual_keys", "zoo_train_frames")
CRITERION = {
    "typical": f"|mean GT objects per frame of the window - median GT objects per frame of its sequence| <= {TYPICAL}",
    "F": (f"{F_LENGTHS.start}-{F_LENGTHS.stop - 1} frames, typical, >= 1 Car track and >= 1 Pedestrian track, "
          f"{F_KEYS[0]}-{F_KEYS[1]} manual key boxes (v2.1); the pair from two different sequences minimising "
          "D = |b1-b2|/((b1+b2)/2) + |p1-p2| + |r1-r2| (b GT boxes, p Pedestrian share of the boxes, r v2.1 "
          "effort ratio); ties: lower sequence, then start, then length; F1 = the one of the lower sequence"),
    "S": (f"{S_LENGTH} frames, typical, from a third sequence, >= {S_MIN_CAR_TRACKS} Car tracks and "
          f">= {S_MIN_PED_TRACKS} Pedestrian track; closest to its sequence median, then lower sequence, then start"),
}


# ------------------------------------------------------------------ detections
def detect(out: Path, sequences: list[str], data_root: Path) -> None:
    """Detections of the study model per sequence (<out>/<seq>.json), points cropped to the camera FOV."""
    from dataclasses import asdict

    from detection.detector import Detector
    from detection.registry import get_registry
    from ingestion.calibration import Calibration
    from ingestion.frame import Frame
    from ingestion.sequence import SequenceLoader

    todo = [s for s in sequences if not (out / f"{s}.json").exists()]
    if not todo:
        return
    out.mkdir(parents=True, exist_ok=True)
    e = get_registry().get(MODEL)
    det = Detector(e.config, e.checkpoint, score_threshold=e.hint_min_score, fov="auto")
    for s in todo:
        calib = Calibration.from_file(data_root / "training" / "calib" / f"{s}.txt")
        seq = SequenceLoader(data_root, "training", s)
        frames = []
        for i in range(len(seq)):
            p = seq[i].points
            frames.append([asdict(b) for b in det.predict(Frame(s, i, p[calib.in_image_fov(p[:, :3])]))])
        (out / f"{s}.json").write_text(json.dumps({"model": MODEL, "frames": frames, "fov": det.last_fov}))
        print(f"detected {s}: {len(seq)} frames, fov {det.last_fov}", flush=True)


# ------------------------------------------------------------------ windows
def window_rows(det_dir: Path, sequences: list[str], data_root: Path, lengths,
                hint_min: float) -> tuple[dict, list[dict]]:
    """(per-sequence info, one row per window of every length in `lengths`, start step STEP)."""
    from common.boxes import BoundingBox3D
    from detection.fov import describe
    from evaluation.ground_truth import filter_to_camera_fov, load_frame_gt
    from experiments.lib.effort import DEFAULT_THRESHOLDS
    from experiments.lib.effort_v2 import tool_initial_fill
    from experiments.lib.effort_v21 import effort_v21
    from ingestion.calibration import Calibration
    from ingestion.loader import parse_tracking_labels
    from ingestion.sequence import frame_numbers
    from tracking.tracker import Tracker
    from verification.hints import hint_candidates, view_mask

    overlap = {s["sequence"]: s for s in
               json.loads((PROJECT_ROOT / "splits/tracking_overlap_report.json").read_text())["sequences"]}
    rows, info = [], {}
    for s in sequences:
        calib = Calibration.from_file(data_root / "training" / "calib" / f"{s}.txt")
        labels = parse_tracking_labels(data_root / "training" / "label_02" / f"{s}.txt")
        stored = json.loads((det_dir / f"{s}.json").read_text())
        mask = view_mask(describe(stored["fov"]))
        dets = [[BoundingBox3D(**b) for b in f] for f in stored["frames"]]
        ids = frame_numbers(data_root / "training" / "velodyne" / s)   # by frame number (ADR 0043)
        gts = [load_frame_gt(labels.get(ids[i], []), calib)[0] for i in range(len(dets))]
        seen = {m["tracking_frame"] for m in overlap[s]["matched"] if m["object_split"] == "train"}
        med = statistics.median(len(g) for g in gts)
        info[s] = {"frames": len(dets), "median_objects_per_frame": med, "zoo_train_frames": len(seen),
                   "fov": stored["fov"]}
        for length in lengths:
            for a in range(0, len(dets) - length + 1, STEP):
                w = range(a, a + length)
                g = [gts[i] for i in w]
                boxes = [b for f in g for b in f]
                cls = Counter(b.label for b in boxes)
                tracks = {(b.label, b.track_id) for b in boxes}
                tr = Tracker(min_hits=MIN_HITS, max_age=MAX_AGE)
                tracked = [tr.update([d for d in dets[i] if d.score >= SYSTEM_THRESHOLD]) for i in w]
                hints = sum(len(hint_candidates(dets[i], t, SYSTEM_THRESHOLD, hint_min, mask)) for i, t in zip(w, tracked, strict=True))
                filled = tool_initial_fill(tracked)
                nfill = sum(map(len, filled)) - sum(map(len, tracked))
                eff = effort_v21(g, [filter_to_camera_fov(t, calib) for t in filled], DEFAULT_THRESHOLDS, None,
                                 n_initial_fill_boxes=nfill)
                rows.append({"seq": s, "L": length, "start": a, "boxes": len(boxes), "mean_per_frame": len(boxes) / length,
                             "seq_median": med, "car": cls["Car"], "ped": cls["Pedestrian"], "cyc": cls["Cyclist"],
                             "ped_share": cls["Pedestrian"] / len(boxes) if boxes else 0.0,
                             "car_tracks": sum(1 for t in tracks if t[0] == "Car"),
                             "ped_tracks": sum(1 for t in tracks if t[0] == "Pedestrian"),
                             "tracks": len(tracks), "hints_per_frame": hints / length,
                             "v21_ratio": eff["effort_ratio"], "v21_cost": eff["effort_cost"],
                             "manual_keys": eff["n_manual_keys"], "zoo_train_frames": sum(1 for i in w if i in seen)})
    return info, rows


# ------------------------------------------------------------------ criterion
def typical(r: dict) -> bool:
    return abs(r["mean_per_frame"] - r["seq_median"]) <= TYPICAL


def distance(a: dict, b: dict) -> float:
    return (abs(a["boxes"] - b["boxes"]) / ((a["boxes"] + b["boxes"]) / 2) + abs(a["ped_share"] - b["ped_share"])
            + abs(a["v21_ratio"] - b["v21_ratio"]))


def f_candidates(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r["L"] in F_LENGTHS and typical(r) and r["car_tracks"] >= 1 and r["ped_tracks"] >= 1
            and F_KEYS[0] <= r["manual_keys"] <= F_KEYS[1]]


def choose(rows: list[dict]) -> dict:
    """{"F1", "F2", "S", "D", "next_D"} by the criterion (CRITERION); ValueError when nothing qualifies."""
    cand = f_candidates(rows)

    def order(r):
        return (r["seq"], r["start"], r["L"])

    pairs = []
    for a, b in combinations(cand, 2):
        if a["seq"] == b["seq"]:
            continue
        a, b = sorted((a, b), key=order)
        pairs.append((round(distance(a, b), 12), order(a), order(b), a, b))
    if not pairs:
        raise ValueError("no pair of task fragments meets the criterion")
    pairs.sort(key=lambda p: p[:3])
    d, _, _, f1, f2 = pairs[0]
    s_cand = [r for r in rows if r["L"] == S_LENGTH and typical(r) and r["seq"] not in (f1["seq"], f2["seq"])
              and r["car_tracks"] >= S_MIN_CAR_TRACKS and r["ped_tracks"] >= S_MIN_PED_TRACKS]
    if not s_cand:
        raise ValueError("no training fragment meets the criterion")
    s = min(s_cand, key=lambda r: (abs(r["mean_per_frame"] - r["seq_median"]), r["seq"], r["start"]))
    return {"F1": f1, "F2": f2, "S": s, "D": d, "next_D": pairs[1][0] if len(pairs) > 1 else None,
            "f_candidates": len(cand), "f_candidate_sequences": sorted({r["seq"] for r in cand}),
            "s_candidates": len(s_cand)}


def fragment_entry(fid: str, r: dict) -> dict:
    return {"id": fid, "sequence": r["seq"], "start": r["start"], "frames": r["L"],
            "kitti_frames": f"{r['start']}-{r['start'] + r['L'] - 1}", "gt_boxes": r["boxes"],
            "gt_per_frame": round(r["mean_per_frame"], 4), "sequence_median_per_frame": r["seq_median"],
            "car": r["car"], "pedestrian": r["ped"], "cyclist": r["cyc"], "pedestrian_share": round(r["ped_share"], 4),
            "car_tracks": r["car_tracks"], "pedestrian_tracks": r["ped_tracks"], "tracks": r["tracks"],
            "predicted_v21_ratio": round(r["v21_ratio"], 4), "predicted_v21_cost": r["v21_cost"],
            "manual_key_boxes": r["manual_keys"], "expected_hints_per_frame": round(r["hints_per_frame"], 4)}


def _git_commit() -> str | None:
    out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=False)
    return out.stdout.strip() or None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--detections", type=Path, required=True, help="folder of the per-sequence detections")
    p.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data" / "raw")
    p.add_argument("--selection-out", type=Path, default=PROJECT_ROOT / "results" / "ADR0042" / "fragment_selection.json")
    p.add_argument("--fragments-out", type=Path, default=PROJECT_ROOT / "study" / "docs" / "fragments.json")
    args = p.parse_args(argv)

    from detection.registry import get_registry

    test = json.loads((PROJECT_ROOT / "splits" / "kitti_tracking_dev_test_v2.json").read_text())["test"]
    detect(args.detections, test, args.data_root)
    lengths = sorted({S_LENGTH, *F_LENGTHS})
    e = get_registry().get(MODEL)
    info, rows = window_rows(args.detections, test, args.data_root, lengths, e.hint_min_score)
    pick = choose(rows)
    conditions = {
        "model": MODEL, "config_hash": e.config_hash, "checkpoint_hash": e.checkpoint_hash,
        "detector_score_threshold": e.hint_min_score, "system_threshold": SYSTEM_THRESHOLD,
        "tracker": {"min_hits": MIN_HITS, "max_age": MAX_AGE},
        "points": "cropped to the camera FOV (Calibration.in_image_fov), then a folder without calibration: "
                  "the detector's azimuth crop",
        "tracker_reset": "at the window start (a fragment is its own sequence)",
        "gt": "evaluation.ground_truth.load_frame_gt, classes Car / Pedestrian / Cyclist",
        "effort": "experiments.lib.effort_v21.effort_v21, unit weights, DEFAULT_THRESHOLDS, after "
                  "tool_initial_fill, predictions in the camera FOV",
        "hints": f"verification.hints.hint_candidates [{e.hint_min_score}, {SYSTEM_THRESHOLD}), the detector's view",
        "cudnn": "PyTorch defaults (as the application)", "window_start_step": STEP,
    }
    chosen = {k: pick[k] for k in ("S", "F1", "F2")}
    selection = {
        "what": "ADR 0042 fragment selection: statistics of every window of the KITTI tracking test sequences "
                "(split v2) and the chosen fragments",
        "date": dt.date.today().isoformat(), "git_commit": _git_commit(), "conditions": conditions,
        "criterion": CRITERION, "sequences": info,
        "selected": chosen, "D": pick["D"], "next_best_D": pick["next_D"],
        "f_candidates": pick["f_candidates"], "f_candidate_sequences": pick["f_candidate_sequences"],
        "s_candidates": pick["s_candidates"],
        "window_columns": list(COLUMNS),
    }
    windows = [[round(r[c], 4) if isinstance(r[c], float) else r[c] for c in COLUMNS] for r in rows]
    head = json.dumps(selection, indent=1)[:-2]            # without the closing "\n}": the windows follow, one per line
    body = ",\n".join("  " + json.dumps(w) for w in windows)
    args.selection_out.parent.mkdir(parents=True, exist_ok=True)
    args.selection_out.write_text(f'{head},\n "windows": [\n{body}\n ]\n}}\n', encoding="utf-8")
    fragments = {"model": MODEL, "split": "kitti_tracking_dev_test_v2 (test)", "criterion": CRITERION,
                 "D": round(pick["D"], 4), "selection": "results/ADR0042/fragment_selection.json",
                 "fragments": [fragment_entry(k, chosen[k]) for k in ("S", "F1", "F2")]}
    args.fragments_out.parent.mkdir(parents=True, exist_ok=True)
    args.fragments_out.write_text(json.dumps(fragments, indent=1) + "\n", encoding="utf-8")
    for k in ("S", "F1", "F2"):
        r = chosen[k]
        print(f"{k}: {r['seq']} frames {r['start']}-{r['start'] + r['L'] - 1} ({r['L']}), GT {r['boxes']}, "
              f"Ped share {r['ped_share']:.3f}, v2.1 {r['v21_ratio']:.3f}, keys {r['manual_keys']}, "
              f"hints/frame {r['hints_per_frame']:.2f}")
    print(f"D = {pick['D']:.3f} (next {pick['next_D']:.3f}); F candidates {pick['f_candidates']} in "
          f"{pick['f_candidate_sequences']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
