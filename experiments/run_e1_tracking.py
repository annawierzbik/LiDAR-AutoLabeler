"""E1 tracking baseline: the system's Detector + Tracker (default parameters) on KITTI tracking
sequences, CLEAR MOT with 3D IoU matching (evaluation/tracking_metrics.py), per sequence and pooled.

    python -m experiments.run_e1_tracking --config experiments/configs/E1_tracking.yaml
    python -m experiments.run_e1_tracking --config experiments/configs/E1_tracking.yaml --set "sequences=['0001']"

Per sequence and pooled: MOTA, MOTP (mean 3D IoU of matches), IDS, FRAG, MT, ML, precision/recall,
detection AP40 per class (repo metric), detections per frame, detector and tracker time per frame.
Detections are cached in results/<experiment_id>/cache/<model>/fov_<crop>/ (experiment_id of the config, default E1) with their settings (ADR 0028); the
detector time of each frame is stored with them, so a run that reads the cache still reports it.
The test split needs --final and a frozen dev run (experiments/lib/splits.py).
Writes results/E1/<run_id>.start.json first, then <run_id>.json and <run_id>_per_sequence.csv.
"""
from __future__ import annotations

import csv
import json
import statistics
import time

from detection.fov import sequence_mode
from experiments.lib.config import base_parser, load_config
from experiments.lib.paths import KITTI_TRACKING_ROOT, PROJECT_ROOT
from experiments.lib.results_io import finish_run, log_start, start_run
from experiments.lib.splits import check_model_sequences, check_split_access
from experiments.lib.tracking_eval import (
    RAW_THRESHOLD,
    cache_meta,
    detection_cache,
    evaluate_sequences,
    load_cached_detections,
    save_detections,
)
from experiments.run_model_tracking_eval import resolve_sequences
from ingestion.sequence import SequenceLoader
from tracking.tracker import Tracker

CLASSES = ("Car", "Pedestrian", "Cyclist")


def time_stats(seconds: list[float]) -> dict:
    """Per-frame times in ms: n, mean, median, IQR, p90, max."""
    if not seconds:
        return {"n": 0}
    ms = sorted(1000.0 * s for s in seconds)
    q = statistics.quantiles(ms, n=20) if len(ms) > 1 else [ms[0]] * 19   # 5 % steps
    return {"n": len(ms), "mean_ms": statistics.fmean(ms), "median_ms": statistics.median(ms),
            "q25_ms": q[4], "q75_ms": q[14], "p90_ms": q[17], "max_ms": ms[-1]}


def count_stats(dets: list[list], threshold: float) -> dict:
    n_raw = [len(f) for f in dets]
    n_thr = [sum(b.score >= threshold for b in f) for f in dets]
    return {"frames": len(dets), "per_frame_raw_mean": statistics.fmean(n_raw) if n_raw else 0.0,
            "per_frame_at_threshold_mean": statistics.fmean(n_thr) if n_thr else 0.0,
            "raw_total": sum(n_raw), "at_threshold_total": sum(n_thr)}


def split_part(spec) -> str | None:
    return spec.partition(":")[2] if isinstance(spec, str) else None


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument("--final", action="store_true", help="evaluate the test split (needs --frozen-from)")
    parser.add_argument("--frozen-from", default=None, help="run id of the dev run whose settings are frozen")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    part = split_part(cfg["sequences"])
    access = check_split_access(part if part in ("dev", "test") else "custom", final=args.final,
                                frozen_from=args.frozen_from)
    model = cfg["models"][cfg["model"]]
    cfg_file, weights = PROJECT_ROOT / model["cfg"], PROJECT_ROOT / model["weights"]
    seqs = resolve_sequences(cfg["sequences"])
    check_model_sequences(cfg["model"], seqs, cfg.get("full_train_models"), cfg.get("clean_sequences"))
    exp = cfg.get("experiment_id", "E1")
    fov = cfg["detector_fov"]
    loaders = {s: SequenceLoader(KITTI_TRACKING_ROOT, "training", s) for s in seqs}
    resolved = {s: sequence_mode(loaders[s], fov) for s in seqs}
    run = start_run(exp, cfg, seed=cfg["seed"], tag=f"tracking_{cfg['model']}", dataset="kitti_tracking",
                    split=access["split"], model=cfg["model"], weights=weights,   # "dev": --frozen-from checks it
                    detector_fov=next(iter(set(resolved.values()))) if len(set(resolved.values())) == 1 else resolved)
    print(f"start: {log_start(run)}")

    detector = None
    trk = cfg["tracking"]
    detections, det_times, trk_times, source = {}, {}, {}, {}
    for s in seqs:
        loader = loaders[s]
        cache = detection_cache(exp, cfg["model"], resolved[s], s)
        meta = cache_meta(cfg_file, weights, resolved[s])
        dets, used, reasons = load_cached_detections(cache, meta, len(loader))
        for r in reasons:
            print(f"    cache: {r}")
        if dets is not None:
            det_times[s] = json.loads(used.read_text()).get("seconds_per_frame", [])
            source[s] = f"cache {used.name}"
        else:
            if detector is None:
                from detection.detector import (
                    Detector,  # heavy import, only when detecting
                )
                detector = Detector(cfg_file=cfg_file, checkpoint=weights, score_threshold=RAW_THRESHOLD, fov=fov)
            dets, det_times[s] = [], []
            for i in range(len(loader)):
                frame = loader[i]                       # reading the .bin is not part of the detector time
                t0 = time.perf_counter()
                dets.append(detector.predict(frame))
                det_times[s].append(time.perf_counter() - t0)
            save_detections(cache, meta, dets, det_times[s])
            source[s] = "detected"
        detections[s] = dets
        # tracker alone (same input as in the evaluation below), for its time per frame
        tracker, trk_times[s] = Tracker(**trk.get("tracker", {})), []
        for f in dets:
            kept = [d for d in f if d.score >= trk["threshold"]]
            t0 = time.perf_counter()
            tracker.update(kept)
            trk_times[s].append(time.perf_counter() - t0)
        print(f"  {s}: {len(dets)} frames, {source[s]}, detector {time_stats(det_times[s]).get('median_ms', float('nan')):.1f} ms/frame (median)")

    res = evaluate_sequences(seqs, detections, trk["threshold"], trk.get("tracker", {}), trk["match_iou"])
    per_seq = res["per_sequence"]
    for s in seqs:
        per_seq[s]["detections"] = count_stats(detections[s], trk["threshold"])
        per_seq[s]["time"] = {"detector": time_stats(det_times[s]), "tracker": time_stats(trk_times[s]),
                              "detections_from": source[s]}
    all_det = [t for s in seqs for t in det_times[s]]
    all_trk = [t for s in seqs for t in trk_times[s]]
    tracker_params = {k: getattr(Tracker(**trk.get("tracker", {})), k)
                      for k in ("iou_threshold", "max_age", "min_hits", "association", "max_center_distance",
                                "size_ema", "motion_model")}
    metrics = {
        "split_access": {**access, "purpose": cfg["purpose"], "tuned": False},
        "sequences": seqs,
        "tracker_params": tracker_params,
        "matching": {"measure": "3D IoU", "match_iou": trk["match_iou"], "score_threshold": trk["threshold"],
                     "raw_threshold": RAW_THRESHOLD},
        **res,
        "pooled_detections": count_stats([f for s in seqs for f in detections[s]], trk["threshold"]),
        "pooled_time": {"detector": time_stats(all_det), "tracker": time_stats(all_trk)},
    }
    for subset in cfg.get("class_subsets") or []:     # e.g. [Car]: CLEAR MOT of these classes only
        sub = evaluate_sequences(seqs, detections, trk["threshold"], trk.get("tracker", {}), trk["match_iou"],
                                 classes=tuple(subset))
        metrics.setdefault("class_subsets", {})["+".join(subset)] = {
            "per_sequence": {s: v["tracking"] for s, v in sub["per_sequence"].items()},
            "pooled_tracking": sub["pooled_tracking"]}

    path = finish_run(run, metrics=metrics,
                      timing={"detector_s_total": sum(all_det), "tracker_s_total": sum(all_trk)},
                      notes="tracker and score threshold: system defaults (not tuned); detector time = "
                            "Detector.predict per frame without reading the file; tracker time = Tracker.update")
    csv_path = path.with_name(f"{run['run_id']}_per_sequence.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sequence", "frames", "gt_objects", "gt_tracks", "dets_per_frame_raw", "dets_per_frame_thr",
                    "MOTA", "MOTP_mean_iou", "IDS", "FRAG", "MT", "ML", "precision", "recall",
                    *(f"{c}_AP40" for c in CLASSES), "detector_ms_median", "tracker_ms_median"])
        rows = [(s, per_seq[s]) for s in seqs] + [("pooled", {"tracking": res["pooled_tracking"],
                                                             "detection": res["pooled_detection"],
                                                             "detections": metrics["pooled_detections"],
                                                             "time": metrics["pooled_time"]})]
        for s, v in rows:
            t, d, n, tm = v["tracking"], v["detection"], v["detections"], v["time"]
            w.writerow([s, t["frames"], t["gt_objects"], t["gt_tracks"], f"{n['per_frame_raw_mean']:.3f}",
                        f"{n['per_frame_at_threshold_mean']:.3f}", f"{t['MOTA']:.6f}", f"{t['MOTP_mean_iou']:.6f}",
                        t["id_switches"], t["fragmentations"], t["mostly_tracked"], t["mostly_lost"],
                        f"{t['precision']:.6f}", f"{t['recall']:.6f}", *(f"{d[c]['AP40']:.6f}" for c in CLASSES),
                        f"{tm['detector'].get('median_ms', float('nan')):.3f}",
                        f"{tm['tracker'].get('median_ms', float('nan')):.3f}"])
    p, d = res["pooled_tracking"], res["pooled_detection"]
    print(f"pooled MOTA {p['MOTA']:.4f} MOTP {p['MOTP_mean_iou']:.4f} IDS {p['id_switches']} | AP40 " +
          ", ".join(f"{c} {d[c]['AP40'] * 100:.2f}" for c in CLASSES))
    for name, sub in metrics.get("class_subsets", {}).items():
        q = sub["pooled_tracking"]
        print(f"pooled {name} only: MOTA {q['MOTA']:.4f} MOTP {q['MOTP_mean_iou']:.4f} IDS {q['id_switches']} "
              f"MT {q['mostly_tracked']} ML {q['mostly_lost']}")
    print(f"result: {path}\ncsv: {csv_path}")


if __name__ == "__main__":
    main()
