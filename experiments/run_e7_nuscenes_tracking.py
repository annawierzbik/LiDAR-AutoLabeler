"""E7: the system's tracker and the annotator-effort models on nuScenes v1.0-mini, no training, no
tuning (ADR 0035). CPU only.

    python -m experiments.run_e7_nuscenes_tracking --config experiments/configs/E7_nuscenes_tracking.yaml

Detections of every converted 10 Hz frame come from the E6 cache (same model, variant and crop; a
missing cache is an error, nothing is detected here). Per model and configuration (score threshold,
min_hits, max_age of the frozen test plan):
* the tracker runs on every 10 Hz frame (detections >= the score threshold), so max_age and min_hits
  count 10 Hz frames as on KITTI;
* CLEAR MOT (evaluation.tracking_metrics.TrackingEvaluator, match IoU 0.3) and the effort models v1,
  v2 and v2.1 (experiments/lib/effort*.py, KITTI thresholds and unit weights) see the keyframe
  subsequence only, where GT exists. For v2 / v2.1 the tool's initial gap filling runs on that
  subsequence (MAX_GAP = 3 keyframes = 1.5 s);
* view: GT of the evaluated classes and tracks whose box center lies outside the azimuth wedge of the
  detector crop are dropped, ignore regions are kept (as E6), in place of the KITTI camera filter.
Subsets: all three classes; Car; Car per distance bin. For a class subset, GT and tracks of other
classes are dropped and the ignore regions kept (as tracking_eval.evaluate_sequence with `classes`).
For a distance bin, CLEAR MOT turns Car GT outside the bin into ignore regions and drops Car tracks
outside it (as experiments/lib/distance_bins.py for AP); the effort models have no ignore regions, so
there Car GT and Car tracks outside the bin are dropped. Distance = horizontal distance of the box
center from the LiDAR.
"""
from __future__ import annotations

import itertools
import json

from detection.fov import AZIMUTH_THETA_DEG, describe
from evaluation.ground_truth import load_frame_gt
from evaluation.tracking_metrics import TrackingEvaluator, pool_tracking_summaries
from experiments.lib.config import base_parser, load_config
from experiments.lib.distance_bins import bin_label, distance, in_bin
from experiments.lib.effort import DEFAULT_THRESHOLDS, effort_v1, pool_effort
from experiments.lib.effort_v2 import effort_v2, pool_effort_v2, tool_initial_fill
from experiments.lib.effort_v21 import effort_v21, pool_effort_v21
from experiments.lib.paths import NUSCENES_MINI_CONVERTED, PROJECT_ROOT
from experiments.lib.results_io import finish_run, log_start, start_run
from experiments.lib.tracking_eval import (
    cache_meta,
    detection_cache,
    load_cached_detections,
    only_classes,
)
from experiments.lib.variants import tracks_per_frame
from experiments.run_e6_nuscenes_detection import in_wedge, scene_info
from ingestion.calibration import Calibration
from ingestion.loader import parse_tracking_labels
from verification.interpolation import MAX_GAP

EFFORT_NOTE = ("Effort is computed on the 2 Hz keyframes: the annotation unit of the effort models is the "
               "keyframe sequence, MAX_GAP = 3 keyframes = 1.5 s (on KITTI 3 frames at 10 Hz = 0.3 s) and the "
               "tool's initial gap filling runs on the keyframes. Effort numbers on nuScenes are therefore not "
               "directly comparable with KITTI.")
UNITS_NOTE = ("Tracker max_age and min_hits count 10 Hz frames (max_age 5 = 0.5 s, max_age 3 = 0.3 s, "
              "min_hits 3 = 0.3 s); CLEAR MOT counts keyframes (2 Hz).")


def subsets(bins: list) -> dict[str, tuple]:
    """{name: (classes or None, (lo, hi) or None)}."""
    out = {"all": (None, None), "Car": (("Car",), None)}
    for lo, hi in itertools.pairwise(bins):
        out[f"Car {bin_label(lo, hi)}"] = (("Car",), (lo, hi))
    return out


def in_view(boxes: list, view: str) -> list:
    if view == "full360":
        return list(boxes)
    return [b for b, k in zip(boxes, in_wedge(boxes), strict=True) if k]


def keyframe_gt(variant: str, scene: str, info: dict, view: str) -> tuple[list[int], list, list]:
    """(keyframe indices, GT per keyframe, ignore regions per keyframe) restricted to the view."""
    root = NUSCENES_MINI_CONVERTED / variant / "training"
    calib = Calibration.from_file(root / "calib" / f"{scene}.txt")
    labels = parse_tracking_labels(root / "label_02" / f"{scene}.txt")
    keys, gts, ignores = [], [], []
    for i, fr in enumerate(info["frames"]):
        if fr["frame"] != i:
            raise SystemExit(f"{scene}: frame list is not 0..n-1")
        if not fr["is_key_frame"]:
            continue
        gt, ign = load_frame_gt(labels.get(i, []), calib)
        keys.append(i)
        gts.append(in_view(gt, view))
        ignores.append(ign)
    return keys, gts, ignores


def split_bin(boxes: list, rng: tuple | None) -> tuple[list, list]:
    """(boxes inside the distance bin, boxes outside); everything inside when rng is None."""
    if rng is None:
        return list(boxes), []
    lo, hi = rng
    inside = [b for b in boxes if in_bin(distance(b), lo, hi)]
    return inside, [b for b in boxes if not in_bin(distance(b), lo, hi)]


def score_scene(gts: list, ignores: list, tracks: list, classes, rng, match_iou: float, eff: dict,
                view: str) -> dict:
    """CLEAR MOT and effort v1 / v2 / v2.1 of one scene for one subset; `tracks` = confirmed tracks
    per keyframe, before the view filter."""
    th = eff.get("thresholds") or DEFAULT_THRESHOLDS
    trk_eval = TrackingEvaluator(match_iou=match_iou)
    eff_gt, eff_v1, eff_filled = [], [], []
    filled = tool_initial_fill(tracks)
    n_fill = sum(len(f) for f in filled) - sum(len(t) for t in tracks)
    for gt, ign, trk, fil in zip(gts, ignores, tracks, filled, strict=True):
        gt, trk_v = only_classes(gt, classes), only_classes(in_view(trk, view), classes)
        gt_in, gt_out = split_bin(gt, rng)
        trk_in, _ = split_bin(trk_v, rng)
        trk_eval.update(gt_in, list(ign) + gt_out, trk_in)
        eff_gt.append(gt_in)
        eff_v1.append(trk_in)
        eff_filled.append(split_bin(only_classes(in_view(fil, view), classes), rng)[0])
    return {"tracking": trk_eval.summary(),
            "effort": effort_v1(eff_gt, eff_v1, th, eff.get("weights")),
            "effort_v2": effort_v2(eff_gt, eff_filled, th, eff.get("weights_v2"), n_initial_fill_boxes=n_fill),
            "effort_v21": effort_v21(eff_gt, eff_filled, th, eff.get("weights_v21"), n_initial_fill_boxes=n_fill)}


def headline(pooled: dict) -> dict:
    t = pooled["tracking"]
    return {"MOTA": t["MOTA"], "IDS": t["id_switches"], "FRAG": t["fragmentations"], "FP": t["false_positives"],
            "FN": t["false_negatives"], "gt_objects": t["gt_objects"], "gt_tracks": t["gt_tracks"],
            "recall": t["recall"], "precision": t["precision"],
            "effort_v1_ratio": pooled["effort"]["effort_ratio"], "effort_v2_ratio": pooled["effort_v2"]["effort_ratio"],
            "effort_v21_ratio": pooled["effort_v21"]["effort_ratio"],
            "effort_v21_cost": pooled["effort_v21"]["effort_cost"], "manual_keys": pooled["effort_v21"]["n_manual_keys"]}



def main() -> None:
    parser = base_parser(__doc__)
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    exp, variant = cfg["experiment_id"], cfg["variant"]
    view, crop = cfg["view"]["name"], cfg["view"]["crop"]
    resolved = describe(crop)
    infos = scene_info(variant)
    scenes = sorted(infos)
    models = [cfg["main_model"], *cfg["descriptive_models"]]
    subs = subsets(cfg["distance_bins"])
    eff = cfg.get("effort") or {}
    run = start_run(exp, cfg, seed=cfg["seed"], tag="e7_nuscenes_tracking", dataset="nuscenes_mini",
                    split="all 10 scenes (no tuning)", model="+".join(models), detector_fov=crop)
    log_start(run)

    keyframes = {s: keyframe_gt(variant, s, infos[s], view) for s in scenes}
    results = {}
    for name in models:
        m = cfg["models"][name]
        meta = cache_meta(PROJECT_ROOT / m["cfg"], PROJECT_ROOT / m["weights"], resolved, split=f"nuscenes_mini_{variant}")
        dets = {}
        for s in scenes:
            d, _used, reasons = load_cached_detections(
                detection_cache(cfg["cache_experiment"], f"{name}/{variant}", resolved, s), meta, infos[s]["n_frames"])
            if d is None:
                raise SystemExit(f"{name} {s}: no cached detections with these settings {reasons}; run E6 first")
            dets[s] = d
        results[name] = {}
        for cname, c in cfg["configurations"].items():
            per_scene = {sub: {} for sub in subs}
            for s in scenes:
                keys, gts, ignores = keyframes[s]
                tracks = tracks_per_frame(dets[s], c["score_threshold"], c["tracker"])
                tracks_k = [tracks[k] for k in keys]
                for sub, (classes, rng) in subs.items():
                    per_scene[sub][s] = score_scene(gts, ignores, tracks_k, classes, rng, cfg["match_iou"], eff, view)
            out = {}
            for sub in subs:
                v = per_scene[sub]
                pooled = {"tracking": pool_tracking_summaries([v[s]["tracking"] for s in scenes]),
                          "effort": pool_effort([v[s]["effort"] for s in scenes]),
                          "effort_v2": pool_effort_v2([v[s]["effort_v2"] for s in scenes]),
                          "effort_v21": pool_effort_v21([v[s]["effort_v21"] for s in scenes])}
                out[sub] = {"headline": headline(pooled), "pooled": pooled, "per_scene": v}
                h = out[sub]["headline"]
                print(f"  {name:10s} {cname:10s} {sub:10s} MOTA {h['MOTA'] * 100:7.2f}  IDS {h['IDS']:4d}  "
                      f"effort v2.1 {h['effort_v21_ratio']:.4f}  (v1 {h['effort_v1_ratio']:.4f}, v2 "
                      f"{h['effort_v2_ratio']:.4f}; GT boxes {h['gt_objects']})", flush=True)
            results[name][cname] = {"configuration": c, "subsets": out}

    path = finish_run(run, metrics={
        "effort_note": EFFORT_NOTE, "units_note": UNITS_NOTE, "max_gap_keyframes": MAX_GAP,
        "view": {"name": view, "crop": crop, "azimuth_theta_deg": AZIMUTH_THETA_DEG},
        "roles": {"main": cfg["main_model"], "descriptive": cfg["descriptive_models"],
                  "note": "descriptive models: reported only, nothing chosen; no tuning on nuScenes mini"},
        "scenes": {s: {"split": infos[s]["split"], "n_frames": infos[s]["n_frames"],
                       "n_keyframes": infos[s]["n_keyframes"]} for s in scenes},
        "subsets": {k: {"classes": v[0], "distance_m": v[1]} for k, v in subs.items()},
        "results": results},
        notes="E7 tracking and effort on nuScenes mini, ADR 0035. " + EFFORT_NOTE)
    print(f"result: {path}")
    print(json.dumps({"effort_note": EFFORT_NOTE}))


if __name__ == "__main__":
    main()
