"""E1: greedy (system) vs optimal (Hungarian) assignment in the CLEAR MOT evaluator, same tracks.

    python -m experiments.run_e1_matching_check --config experiments/configs/E1_matching_check.yaml

Reads the detections of the E1 tracking run from its cache (same settings, ADR 0028; nothing is
detected here), runs the tracker once per evaluator and compares every tracking metric, per
sequence and pooled. Rates (MOTA, MOTP, precision, recall, MT and ML as a share of the GT tracks)
are compared in percentage points; IDS and FRAG as counts.
Exit code 3 when a pooled rate differs by more than `gate_pp` (then the thesis reports the
Hungarian numbers; the queue stops for a review).
"""
from __future__ import annotations

import sys

from detection.fov import sequence_mode
from evaluation.tracking_metrics import TrackingEvaluator
from experiments.lib.config import base_parser, load_config
from experiments.lib.hungarian_eval import HungarianTrackingEvaluator
from experiments.lib.paths import KITTI_TRACKING_ROOT, PROJECT_ROOT
from experiments.lib.results_io import finish_run, log_start, start_run
from experiments.lib.tracking_eval import (
    cache_meta,
    detection_cache,
    evaluate_sequences,
    load_cached_detections,
)
from experiments.run_model_tracking_eval import resolve_sequences
from ingestion.sequence import SequenceLoader

GATE_EXIT = 3


def rates(t: dict) -> dict:
    """Tracking metrics as percentages (MT/ML relative to the GT tracks)."""
    n = t["gt_tracks"] or 1
    return {"MOTA": 100 * t["MOTA"], "MOTP_mean_iou": 100 * t["MOTP_mean_iou"], "precision": 100 * t["precision"],
            "recall": 100 * t["recall"], "MT_share": 100 * t["mostly_tracked"] / n, "ML_share": 100 * t["mostly_lost"] / n}


def compare(a: dict, b: dict) -> dict:
    ra, rb = rates(a), rates(b)
    return {"rates_pp": {k: rb[k] - ra[k] for k in ra},
            "counts": {k: b[k] - a[k] for k in ("id_switches", "fragmentations", "mostly_tracked", "mostly_lost",
                                                 "num_matches", "false_positives", "false_negatives")}}


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args.config, args.overrides)
    model = cfg["models"][cfg["model"]]
    cfg_file, weights = PROJECT_ROOT / model["cfg"], PROJECT_ROOT / model["weights"]
    seqs = resolve_sequences(cfg["sequences"])
    resolved = {s: sequence_mode(SequenceLoader(KITTI_TRACKING_ROOT, "training", s), cfg["detector_fov"]) for s in seqs}
    run = start_run("E1", cfg, seed=cfg["seed"], tag="matching_check", dataset="kitti_tracking",
                    split=cfg["sequences"].partition(":")[2] or "custom", model=cfg["model"], weights=weights,
                    detector_fov=next(iter(set(resolved.values()))) if len(set(resolved.values())) == 1 else resolved)
    print(f"start: {log_start(run)}")
    detections = {}
    for s in seqs:
        n = len(SequenceLoader(KITTI_TRACKING_ROOT, "training", s))
        dets, _used, reasons = load_cached_detections(detection_cache(cfg["cache_experiment"], cfg["model"], resolved[s], s),
                                                     cache_meta(cfg_file, weights, resolved[s]), n)
        if dets is None:
            raise SystemExit(f"{s}: no cached detections with these settings ({reasons}); run run_e1_tracking first")
        detections[s] = dets
    trk = cfg["tracking"]
    res = {name: evaluate_sequences(seqs, detections, trk["threshold"], trk.get("tracker", {}), trk["match_iou"],
                                    evaluator_cls=cls)
           for name, cls in (("greedy", TrackingEvaluator), ("hungarian", HungarianTrackingEvaluator))}
    g, h = res["greedy"], res["hungarian"]
    per_seq = {s: {"diff": compare(g["per_sequence"][s]["tracking"], h["per_sequence"][s]["tracking"]),
                   "frames_assignment_differs": h["per_sequence"][s]["tracking"]["frames_assignment_differs"]}
               for s in seqs}
    pooled = compare(g["pooled_tracking"], h["pooled_tracking"])
    worst = max(abs(v) for v in pooled["rates_pp"].values())
    gate = worst > cfg["gate_pp"]
    metrics = {"sequences": seqs, "match_iou": trk["match_iou"], "gate_pp": cfg["gate_pp"],
               "pooled": {"greedy": g["pooled_tracking"], "hungarian": h["pooled_tracking"], "diff": pooled,
                          "max_abs_rate_diff_pp": worst,
                          "frames_assignment_differs": sum(v["frames_assignment_differs"] for v in per_seq.values())},
               "per_sequence": per_seq, "gate_exceeded": gate}
    path = finish_run(run, metrics=metrics, notes="tracks identical for both evaluators; only CLEAR MOT step 2 differs")
    print("pooled diff (hungarian - greedy), pp:", {k: round(v, 4) for k, v in pooled["rates_pp"].items()})
    print("pooled count diff:", pooled["counts"], "| frames where the assignment differs:",
          metrics["pooled"]["frames_assignment_differs"])
    print(f"result: {path}")
    if gate:
        print(f"GATE: a pooled rate differs by {worst:.3f} pp > {cfg['gate_pp']} pp")
        sys.exit(GATE_EXIT)


if __name__ == "__main__":
    main()
