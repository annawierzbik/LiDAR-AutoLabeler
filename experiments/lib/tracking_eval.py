"""Detector + the system's tracker on KITTI tracking sequences, scored with the repo's metrics.

Same per-frame steps as evaluation/runner.py: evaluate_sequence (detection AP on all detections
above the raw threshold after the camera-FOV filter; tracker fed with detections >= `threshold`;
TrackingEvaluator on the FOV-filtered tracks), but with the detector passed in, so any model can be
used, and detections cached per model in the runner's JSON format.

Each cache file stores the settings it was made with (verification/cache.py make_meta: detector
config hash, checkpoint fingerprint, score threshold, resolved FOV crop, split). A file is reused only
when all of them match the current run; a file with other settings or without metadata (written
before this check existed) is never reused: the detections are recomputed and written next to it
(<seq>_c<key>.json), the old file is kept. Stricter than verification/cache.py, which still reuses
files without metadata for the crop "none".
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

from common.boxes import BoundingBox3D
from evaluation.detection_metrics import DetectionEvaluator
from evaluation.ground_truth import filter_to_camera_fov, load_frame_gt
from evaluation.tracking_metrics import TrackingEvaluator, pool_tracking_summaries
from experiments.lib.paths import KITTI_TRACKING_ROOT, cache_dir
from ingestion.calibration import Calibration
from ingestion.loader import parse_tracking_labels
from ingestion.sequence import SequenceLoader, frame_numbers
from tracking.tracker import Tracker
from verification import cache as cache_meta_lib

RAW_THRESHOLD = 0.1   # as evaluation/runner.py: AP needs the whole score range


def detection_cache(experiment_id: str, model: str, fov: str, seq: str) -> Path:
    """Cache file of one model's detections on one sequence with the resolved FOV crop `fov`
    (detection.fov.describe). Runs before the crop existed used fov "none" and the path without
    the fov folder, which is kept for them."""
    root = cache_dir(experiment_id) / model
    if fov != "none":
        root = root / ("fov_" + fov.replace(":", "_"))
    return root / f"{seq}.json"


def cache_meta(cfg_file, checkpoint, fov: str, score_threshold: float = RAW_THRESHOLD,
               split: str = "training") -> dict:
    """Settings stored with (and compared against) a cache file; `fov` = the resolved crop."""
    return cache_meta_lib.make_meta(score_threshold, cfg_file=cfg_file, checkpoint=checkpoint, fov=fov, split=split)


def load_cached_detections(path: Path, meta: dict, n_frames: int) -> tuple[list | None, Path | None, list[str]]:
    """(detections, file, reasons). Detections from `path` or its configuration-keyed variant when
    that file was made with exactly `meta` for frames 0..n_frames; otherwise (None, None, why each
    existing candidate was not used)."""
    if cache_meta_lib.weights_missing(meta):
        raise FileNotFoundError(f"checkpoint {meta['checkpoint']} is missing; a cache cannot be checked against it")
    reasons = []
    for p in (cache_meta_lib.keyed_path(path, meta), Path(path)):
        if not p.is_file():
            continue
        data = json.loads(p.read_text())
        stored = data.get("meta")
        if stored is None:
            reasons.append(f"{p.name}: no settings metadata (written before the cache check); not reused")
            continue
        diff = cache_meta_lib.differences(stored, meta)
        if diff:
            reasons.append(f"{p.name}: made with other settings ({'; '.join(diff)})")
            continue
        if (data.get("start"), data.get("stop")) != (0, n_frames):
            reasons.append(f"{p.name}: frames {data.get('start')}..{data.get('stop')}, need 0..{n_frames}")
            continue
        return [[BoundingBox3D(**b) for b in frame] for frame in data["frames"]], p, reasons
    return None, None, reasons


def save_detections(path: Path, meta: dict, dets: list, seconds_per_frame: list[float] | None = None) -> Path:
    """Write detections with their settings; `path` itself unless a file with other or unknown
    settings is there (then <seq>_c<key>.json next to it, the old file is kept). `seconds_per_frame`
    (detector time of each frame) is stored for information, it is not compared."""
    out = cache_meta_lib.output_path(path, meta)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {"start": 0, "stop": len(dets), "frames": [[asdict(b) for b in f] for f in dets], "meta": meta}
    if seconds_per_frame is not None:
        data["seconds_per_frame"] = list(seconds_per_frame)
    out.write_text(json.dumps(data))
    return out


def detect_sequence(make_detector, seq: str, cache: Path, meta: dict,
                    split: str = "training", root: Path = KITTI_TRACKING_ROOT) -> tuple[list, float | None]:
    """(detections per frame, seconds spent detecting or None when read from the cache).
    `make_detector()` is called only when the detections have to be computed. `root`: data root in
    the KITTI tracking layout (default KITTI tracking; nuScenes mini converted by ADR 0035)."""
    loader = SequenceLoader(root, split, seq)
    dets, used, reasons = load_cached_detections(cache, meta, len(loader))
    for r in reasons:
        print(f"    cache: {r}")
    if dets is not None:
        print(f"    cache: using {used.name} (same settings)")
        return dets, None
    detector = make_detector()
    t0 = time.perf_counter()
    dets = [detector.predict(loader[i]) for i in range(len(loader))]
    seconds = time.perf_counter() - t0
    save_detections(cache, meta, dets)
    return dets, seconds


def only_classes(boxes: list, classes) -> list:
    """`boxes` of the given classes; all of them if `classes` is None."""
    return list(boxes) if classes is None else [b for b in boxes if b.label in classes]


def evaluate_sequence(seq: str, detections: list, threshold: float, tracker_kwargs: dict,
                      match_iou: float, det_eval: DetectionEvaluator, split: str = "training",
                      evaluator_cls=TrackingEvaluator, classes=None) -> dict:
    """`classes` (e.g. ("Car",)): evaluate only these classes. The tracker still sees every
    detection; GT boxes, detections and tracks of other classes are dropped afterwards (not made
    ignore regions). Matching is between equal classes only, so the counts are exactly the part of
    the all-class counts that belongs to these classes."""
    root = KITTI_TRACKING_ROOT / split
    calib = Calibration.from_file(root / "calib" / f"{seq}.txt")
    labels = parse_tracking_labels(root / "label_02" / f"{seq}.txt")
    frame_ids = frame_numbers(root / "velodyne" / seq)   # detections[i] = i-th scan = labels of frame_ids[i] (ADR 0043)
    seq_det = DetectionEvaluator()
    trk_eval, tracker = evaluator_cls(match_iou=match_iou), Tracker(**tracker_kwargs)
    for i, dets in enumerate(detections):
        gt, ignore = load_frame_gt(labels.get(frame_ids[i], []), calib)
        gt = only_classes(gt, classes)
        in_fov = only_classes(filter_to_camera_fov(dets, calib), classes)
        det_eval.update(gt, ignore, in_fov)
        seq_det.update(gt, ignore, in_fov)
        tracked = tracker.update([d for d in dets if d.score >= threshold])
        trk_eval.update(gt, ignore, only_classes(filter_to_camera_fov(tracked, calib), classes))
    return {"tracking": trk_eval.summary(), "detection": seq_det.summary(score_threshold=threshold)}


def evaluate_sequences(seqs: list[str], detections: dict[str, list], threshold: float, tracker_kwargs: dict,
                       match_iou: float, evaluator_cls=TrackingEvaluator, classes=None) -> dict:
    """`evaluator_cls`: the system's TrackingEvaluator (default) or a drop-in replacement
    (experiments/lib/hungarian_eval.py). `classes`: see evaluate_sequence."""
    det_eval = DetectionEvaluator()
    per_seq = {s: evaluate_sequence(s, detections[s], threshold, tracker_kwargs, match_iou, det_eval,
                                    evaluator_cls=evaluator_cls, classes=classes) for s in seqs}
    return {
        "per_sequence": per_seq,
        "pooled_tracking": pool_tracking_summaries([v["tracking"] for v in per_seq.values()]),
        "pooled_detection": det_eval.summary(score_threshold=threshold),
    }
