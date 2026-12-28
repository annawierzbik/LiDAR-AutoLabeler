"""E8 stage 1: offline smoothing of the tracker output (ADR 0036). Dev only, CPU only.

    python -m experiments.run_e8_smoothing --config experiments/configs/E8_smoothing.yaml

KITTI dev (E1 cache, clean_666, camera crop), configurations a and c: the tracker runs once per
sequence (experiments.lib.smoothing.RecordingTracker, output identical to the system's Tracker), every
smoothing variant changes the reported boxes, then
* CLEAR MOT as tracking_eval.evaluate_sequence (load_frame_gt, camera FOV filter, match IoU 0.3);
* effort v2.1 as variants.effort_for (tool_initial_fill, camera FOV filter) at the default tau_fix and
  shifted by the config's tau_fix_shift (manual baseline recomputed).
Variant `none` must reproduce the E3 grid run of the configuration exactly (CLEAR MOT and effort v2.1
cost), otherwise the script stops. Then the selection rule of the config (written before the run).
nuScenes (descriptive): the same on E7's setting (experiments.run_e7_nuscenes_tracking.score_scene).
"""
from __future__ import annotations

import json

from detection.fov import describe
from evaluation.ground_truth import filter_to_camera_fov, load_frame_gt
from evaluation.tracking_metrics import TrackingEvaluator, pool_tracking_summaries
from experiments.lib.config import base_parser, load_config
from experiments.lib.effort_v2 import tool_initial_fill
from experiments.lib.effort_v21 import effort_v21, pool_effort_v21
from experiments.lib.paths import (
    KITTI_TRACKING_ROOT,
    NUSCENES_MINI_CONVERTED,
    PROJECT_ROOT,
    RESULTS_ROOT,
)
from experiments.lib.results_io import finish_run, log_start, start_run
from experiments.lib.smoothing import smooth_tracks, track_frames
from experiments.lib.splits import check_split_access
from experiments.lib.tracking_eval import (
    cache_meta,
    detection_cache,
    load_cached_detections,
)
from experiments.lib.variants import gt_frames, load_cached
from experiments.run_e3_joint_grid import shifted_thresholds
from experiments.run_e6_nuscenes_detection import scene_info
from experiments.run_e7_nuscenes_tracking import (
    EFFORT_NOTE,
    keyframe_gt,
    score_scene,
    subsets,
)
from ingestion.calibration import Calibration
from ingestion.loader import parse_tracking_labels
from ingestion.sequence import frame_numbers

V21_PARTS = ("n_fix_boxes", "n_key_boxes", "n_delete", "n_reject_tracks", "n_id_switches", "effort_cost",
             "n_manual_keys", "effort_ratio")


def shift_key(shift: float) -> str:
    return f"{shift:+.2f}" if shift else "default"


def kitti_mot(seq: str, tracks: list[list], match_iou: float) -> dict:
    root = KITTI_TRACKING_ROOT / "training"
    calib = Calibration.from_file(root / "calib" / f"{seq}.txt")
    labels = parse_tracking_labels(root / "label_02" / f"{seq}.txt")
    ids = frame_numbers(root / "velodyne" / seq)          # by frame number, not position (ADR 0043)
    ev = TrackingEvaluator(match_iou=match_iou)
    for i, trk in enumerate(tracks):
        gt, ignore = load_frame_gt(labels.get(ids[i], []), calib)
        ev.update(gt, ignore, filter_to_camera_fov(trk, calib))
    return ev.summary()


def kitti_v21(seq: str, tracks: list[list], thresholds: dict) -> dict:
    gts, calib = gt_frames(seq, len(tracks))
    filled = tool_initial_fill(tracks)
    n_fill = sum(len(f) for f in filled) - sum(len(t) for t in tracks)
    return effort_v21(gts, [filter_to_camera_fov(t, calib) for t in filled], thresholds, None,
                      n_initial_fill_boxes=n_fill)


def row(tracking: dict, v21: dict) -> dict:
    return {"MOTA": tracking["MOTA"], "IDS": tracking["id_switches"], "FP": tracking["false_positives"],
            "FN": tracking["false_negatives"], "FRAG": tracking["fragmentations"],
            "v21": {k: {p: e[p] for p in V21_PARTS} for k, e in v21.items()}}



def run_kitti(cfg: dict) -> dict:
    kc = cfg["kitti"]
    part = kc["sequences"].partition(":")[2]
    if part != "dev":
        raise SystemExit("E8 is dev only")
    check_split_access(part)
    from experiments.run_model_tracking_eval import resolve_sequences
    seqs = resolve_sequences(kc["sequences"])
    detections, _resolved = load_cached({**kc, "models": cfg["models"]}, seqs)
    shifts = cfg["tau_fix_shift"]
    out = {}
    for cname, c in cfg["configurations"].items():
        recorded = {s: track_frames(detections[s], c["score_threshold"], c["tracker"]) for s in seqs}
        out[cname] = {}
        for v in cfg["variants"]:
            per_seq, mot, v21 = {}, {}, {shift_key(x): [] for x in shifts}
            for s in seqs:
                tracks = smooth_tracks(*recorded[s], v)
                mot[s] = kitti_mot(s, tracks, cfg["match_iou"])
                per_seq[s] = {"tracking": mot[s], "effort_v21": {}}
                for x in shifts:
                    e = kitti_v21(s, tracks, shifted_thresholds(x))
                    v21[shift_key(x)].append(e)
                    per_seq[s]["effort_v21"][shift_key(x)] = {p: e[p] for p in V21_PARTS}
            pooled_t = pool_tracking_summaries([mot[s] for s in seqs])
            pooled_e = {k: pool_effort_v21(es) for k, es in v21.items()}
            out[cname][v] = {"headline": row(pooled_t, pooled_e), "pooled_tracking": pooled_t,
                             "per_sequence": per_seq}
            h = out[cname][v]["headline"]
            print(f"  kitti {cname:10s} {v:16s} MOTA {h['MOTA'] * 100:6.2f}  IDS {h['IDS']:4d}  v2.1 " + "  ".join(
                f"{k} {e['effort_ratio']:.4f} (fix {e['n_fix_boxes']}, keys {e['n_key_boxes']}, del {e['n_delete']}, "
                f"rej {e['n_reject_tracks']})" for k, e in h["v21"].items()), flush=True)
        ref = json.loads((RESULTS_ROOT / "E3" / f"{c['e3_dev_run']}.json").read_text(encoding="utf-8"))["metrics"]
        none = out[cname].get("none")
        if none is not None:
            same = (ref["sequences"] == seqs and ref["pooled_tracking"] == none["pooled_tracking"]
                    and ref["pooled_effort_v21"]["effort_cost"] == none["headline"]["v21"]["default"]["effort_cost"])
            out[cname]["none_matches_e3"] = same
            if not same:
                raise SystemExit(f"{cname}: variant none does not reproduce {c['e3_dev_run']}")
            print(f"  kitti {cname}: none reproduces {c['e3_dev_run']}")
    return {"sequences": seqs, "results": out}


def select(kitti: dict, rule: dict) -> dict:
    res = kitti["results"][rule["configuration"]]
    ref = res[rule["reference"]]["headline"]
    checks = {}
    for v in rule["candidates"]:
        h = res[v]["headline"]
        c1 = h["v21"]["default"]["effort_ratio"] <= rule["max_ratio_relative"] * ref["v21"]["default"]["effort_ratio"]
        c2 = all(h["v21"][shift_key(x)]["effort_ratio"] <= ref["v21"][shift_key(x)]["effort_ratio"]
                 for x in rule["not_worse_at_shifts"])
        c3 = (h["MOTA"] - ref["MOTA"]) * 100 >= -rule["max_mota_drop_points"]
        checks[v] = {"ratio_2pct_below_none": c1, "not_worse_at_shifts": c2, "mota_drop_ok": c3,
                     "qualifies": c1 and c2 and c3, "ratio": h["v21"]["default"]["effort_ratio"],
                     "MOTA": h["MOTA"]}
    q = [v for v in rule["candidates"] if checks[v]["qualifies"]]
    chosen = min(q, key=lambda v: (checks[v]["ratio"], rule["candidates"].index(v))) if q else None
    return {"rule": rule["text"], "checks": checks, "chosen": chosen,
            "reference_ratio": ref["v21"]["default"]["effort_ratio"], "reference_MOTA": ref["MOTA"]}


def run_nuscenes(cfg: dict) -> dict:
    nc = cfg["nuscenes"]
    variant, view, crop = nc["variant"], nc["view"]["name"], nc["view"]["crop"]
    resolved = describe(crop)
    infos = scene_info(variant)
    scenes = sorted(infos)
    keyframes = {s: keyframe_gt(variant, s, infos[s], view) for s in scenes}
    subs = {k: v for k, v in subsets([0, 20, 40, None]).items() if k in nc["subsets"]}
    out = {}
    for name in nc["models"]:
        m = cfg["models"][name]
        meta = cache_meta(PROJECT_ROOT / m["cfg"], PROJECT_ROOT / m["weights"], resolved, split=f"nuscenes_mini_{variant}")
        dets = {}
        for s in scenes:
            d, _u, reasons = load_cached_detections(detection_cache(nc["cache_experiment"], f"{name}/{variant}", resolved, s),
                                                    meta, infos[s]["n_frames"])
            if d is None:
                raise SystemExit(f"{name} {s}: no cached detections {reasons}; run E6 first")
            dets[s] = d
        out[name] = {}
        for cname, c in cfg["configurations"].items():
            recorded = {s: track_frames(dets[s], c["score_threshold"], c["tracker"]) for s in scenes}
            out[name][cname] = {}
            for v in cfg["variants"]:
                smoothed = {s: smooth_tracks(*recorded[s], v) for s in scenes}
                out[name][cname][v] = {}
                for sub, (classes, rng) in subs.items():
                    mot, v21 = [], {shift_key(x): [] for x in cfg["tau_fix_shift"]}
                    for s in scenes:
                        keys, gts, ignores = keyframes[s]
                        tk = [smoothed[s][k] for k in keys]
                        for x in cfg["tau_fix_shift"]:
                            r = score_scene(gts, ignores, tk, classes, rng, cfg["match_iou"],
                                            {"thresholds": shifted_thresholds(x)}, view)
                            v21[shift_key(x)].append(r["effort_v21"])
                            if x == 0:
                                mot.append(r["tracking"])
                    h = row(pool_tracking_summaries(mot), {k: pool_effort_v21(es) for k, es in v21.items()})
                    out[name][cname][v][sub] = h
                    print(f"  nusc {name:9s} {cname:10s} {v:16s} {sub:4s} MOTA {h['MOTA'] * 100:6.2f}  IDS {h['IDS']:3d}  "
                          f"v2.1 {h['v21']['default']['effort_ratio']:.4f} (fix {h['v21']['default']['n_fix_boxes']}, "
                          f"keys {h['v21']['default']['n_key_boxes']}, del {h['v21']['default']['n_delete']})", flush=True)
    return {"effort_note": EFFORT_NOTE, "view": nc["view"], "variant": variant,
            "converted_root": str(NUSCENES_MINI_CONVERTED.relative_to(PROJECT_ROOT)), "results": out}


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args.config, args.overrides)
    if args.overrides:
        raise SystemExit("E8 stage 1 runs as written: no --set overrides")
    if 0.0 not in cfg["tau_fix_shift"]:
        raise SystemExit("tau_fix_shift must contain 0.0 (the default)")
    run = start_run(cfg["experiment_id"], cfg, seed=cfg["seed"], tag="e8_smoothing_stage1", dataset="kitti_tracking+nuscenes_mini",
                    split="dev (KITTI); all 10 mini scenes (nuScenes, descriptive)", model=cfg["kitti"]["model"],
                    detector_fov=cfg["kitti"]["detector_fov"])
    log_start(run)
    kitti = run_kitti(cfg)
    selection = select(kitti, cfg["selection_rule"])
    print("selection:", json.dumps({v: c["qualifies"] for v, c in selection["checks"].items()}), "chosen:", selection["chosen"])
    nusc = run_nuscenes(cfg)
    path = finish_run(run, metrics={"kitti_dev": kitti, "selection": selection, "nuscenes": nusc,
                                    "tau_fix_shift": cfg["tau_fix_shift"], "variants": cfg["variants"]},
                      notes="E8 stage 1, offline track smoothing, ADR 0036. Dev only; nothing on the test split. "
                            "nuScenes descriptive only. " + EFFORT_NOTE)
    print(f"result: {path}")


if __name__ == "__main__":
    main()
