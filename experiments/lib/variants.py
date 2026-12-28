"""Tracker / threshold variants on cached detections (E2, E3): no detector run, CPU only.

The detections come from the E1 tracking cache (same model, crop and split; ADR 0028). For one
variant (score threshold + tracker parameters) `score_variant` returns what E1 reports (CLEAR MOT
per sequence and pooled, detection AP40 and precision/recall at the threshold) plus the effort
counts of experiments/lib/effort.py (v1) and experiments/lib/effort_v2.py (v2, ADR 0032). The tracker is run twice on the same input (once inside
evaluate_sequences, once here for the effort model); it is deterministic, so both see the same tracks.

Effort model inputs per frame: GT = the evaluated classes of evaluation.ground_truth.load_frame_gt
(Car, Pedestrian, Cyclist, with their KITTI track ids); predictions = confirmed tracks inside the
camera FOV (as in the tracking evaluation). Tracks on ignore classes (Van, Truck, ...) count as
false tracks there, i.e. one delete each: an annotator labelling only the three classes would
delete them too.
"""
from __future__ import annotations

from detection.fov import sequence_mode
from evaluation.ground_truth import filter_to_camera_fov, load_frame_gt
from experiments.lib.effort import DEFAULT_THRESHOLDS, effort_v1, pool_effort
from experiments.lib.effort_v2 import effort_v2, pool_effort_v2, tool_initial_fill
from experiments.lib.effort_v21 import effort_v21, pool_effort_v21
from experiments.lib.paths import KITTI_TRACKING_ROOT, PROJECT_ROOT
from experiments.lib.tracking_eval import (
    cache_meta,
    detection_cache,
    evaluate_sequences,
    load_cached_detections,
    only_classes,
)
from ingestion.calibration import Calibration
from ingestion.loader import parse_tracking_labels
from ingestion.sequence import SequenceLoader, frame_numbers
from tracking.tracker import Tracker

_GT: dict[str, tuple[list, Calibration]] = {}


def load_cached(cfg: dict, seqs: list[str]) -> tuple[dict, dict]:
    """({seq: detections}, {seq: resolved crop}) from the cache of cfg["cache_experiment"]; an error
    if a sequence was not detected with these settings (run run_e1_tracking first)."""
    model = cfg["models"][cfg["model"]]
    cfg_file, weights = PROJECT_ROOT / model["cfg"], PROJECT_ROOT / model["weights"]
    detections, resolved = {}, {}
    for s in seqs:
        loader = SequenceLoader(KITTI_TRACKING_ROOT, "training", s)
        resolved[s] = sequence_mode(loader, cfg["detector_fov"])
        dets, _used, reasons = load_cached_detections(
            detection_cache(cfg["cache_experiment"], cfg["model"], resolved[s], s),
            cache_meta(cfg_file, weights, resolved[s]), len(loader))
        if dets is None:
            raise SystemExit(f"{s}: no cached detections with these settings {reasons}; run run_e1_tracking first")
        detections[s] = dets
    return detections, resolved


def gt_frames(seq: str, n_frames: int) -> tuple[list[list], Calibration]:
    if seq not in _GT:
        root = KITTI_TRACKING_ROOT / "training"
        calib = Calibration.from_file(root / "calib" / f"{seq}.txt")
        labels = parse_tracking_labels(root / "label_02" / f"{seq}.txt")
        ids = frame_numbers(root / "velodyne" / seq)      # by frame number, not position (ADR 0043)
        _GT[seq] = ([load_frame_gt(labels.get(ids[i], []), calib)[0] for i in range(n_frames)], calib)
    return _GT[seq]


def tracks_per_frame(dets: list[list], threshold: float, tracker_kwargs: dict) -> list[list]:
    tracker = Tracker(**tracker_kwargs)
    return [tracker.update([d for d in f if d.score >= threshold]) for f in dets]


def effort_for(seq: str, dets: list[list], threshold: float, tracker_kwargs: dict,
               thresholds: dict | None = None, weights: dict | None = None, weights_v2: dict | None = None,
               models: tuple[str, ...] = ("v1", "v2", "v2.1"), weights_v21: dict | None = None,
               classes: tuple[str, ...] | None = None) -> dict:
    """{"v1": ..., "v2": ..., "v2.1": ...} effort counts of one sequence (ADR 0031, 0032, 0034).
    v1 scores the confirmed tracks inside the camera FOV; v2 and v2.1 first apply the annotation
    tool's initial gap filling to the tracker output (as AnnotationSession.from_tracking), then the crop."""
    gts, calib = gt_frames(seq, len(dets))
    tracks = tracks_per_frame(dets, threshold, tracker_kwargs)
    if classes is not None:     # GT and tracks of these classes only; the tracker still saw every detection
        gts = [only_classes(f, classes) for f in gts]
        tracks = [only_classes(f, classes) for f in tracks]
    th = thresholds or DEFAULT_THRESHOLDS
    out = {}
    if "v1" in models:
        out["v1"] = effort_v1(gts, [filter_to_camera_fov(t, calib) for t in tracks], th, weights)
    if "v2" in models or "v2.1" in models:
        filled = tool_initial_fill(tracks)
        n_fill = sum(len(f) for f in filled) - sum(len(t) for t in tracks)
        preds = [filter_to_camera_fov(t, calib) for t in filled]
        if "v2" in models:
            out["v2"] = effort_v2(gts, preds, th, weights_v2, n_initial_fill_boxes=n_fill)
        if "v2.1" in models:
            out["v2.1"] = effort_v21(gts, preds, th, weights_v21, n_initial_fill_boxes=n_fill)
    return out


def score_variant(seqs: list[str], detections: dict, threshold: float, tracker_kwargs: dict, match_iou: float,
                  effort_thresholds: dict | None = None, effort_weights: dict | None = None,
                  effort_weights_v2: dict | None = None, effort_weights_v21: dict | None = None) -> dict:
    res = evaluate_sequences(seqs, detections, threshold, tracker_kwargs, match_iou)
    eff = {s: effort_for(s, detections[s], threshold, tracker_kwargs, effort_thresholds, effort_weights,
                         effort_weights_v2, weights_v21=effort_weights_v21) for s in seqs}
    for s in seqs:
        res["per_sequence"][s]["effort"] = eff[s]["v1"]
        res["per_sequence"][s]["effort_v2"] = eff[s]["v2"]
        res["per_sequence"][s]["effort_v21"] = eff[s]["v2.1"]
    res["pooled_effort"] = pool_effort([e["v1"] for e in eff.values()])
    res["pooled_effort_v2"] = pool_effort_v2([e["v2"] for e in eff.values()])
    res["pooled_effort_v21"] = pool_effort_v21([e["v2.1"] for e in eff.values()])
    return res


def headline(res: dict) -> dict:
    """The pooled numbers a table row needs."""
    t, d, e = res["pooled_tracking"], res["pooled_detection"], res["pooled_effort"]
    return {"MOTA": t["MOTA"], "MOTP_mean_iou": t["MOTP_mean_iou"], "IDS": t["id_switches"],
            "FRAG": t["fragmentations"], "MT": t["mostly_tracked"], "ML": t["mostly_lost"],
            "precision": t["precision"], "recall": t["recall"], "FP": t["false_positives"],
            "FN": t["false_negatives"], "Car_AP40": d["Car"]["AP40"], "mAP40": d.get("mAP40"),
            "det_precision_Car": d["Car"]["precision"], "det_recall_Car": d["Car"]["recall"],
            "effort_ratio": e["effort_ratio"], **{k: e[k] for k in ("n_delete", "n_add_tracks", "n_missing_boxes",
                                                                     "n_fix_boxes", "n_id_switches", "n_manual_boxes")},
            **({f"v2_{k}": res["pooled_effort_v2"][k] for k in (
                "effort_ratio", "effort_ratio_per_box", "effort_cost", "n_delete", "n_fix_boxes", "n_id_switches",
                "n_key_boxes", "n_add_tracks", "n_missing_boxes", "n_keys_copyable", "n_manual_keys")}
               if "pooled_effort_v2" in res else {}),
            **({f"v21_{k}": res["pooled_effort_v21"][k] for k in (
                "effort_ratio", "effort_ratio_per_box", "effort_cost", "n_delete", "n_reject_tracks", "n_fix_boxes",
                "n_id_switches", "n_key_boxes", "n_gt_tracks_with_reject", "n_greedy_gt_tracks", "n_manual_keys")}
               if "pooled_effort_v21" in res else {})}
