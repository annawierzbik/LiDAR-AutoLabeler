"""E6: KITTI-trained detectors on nuScenes v1.0-mini, no training, no tuning (ADR 0035). GPU.

    python -m experiments.run_e6_nuscenes_detection --config experiments/configs/E6_nuscenes_detection.yaml

For every model, point variant (raw, aligned) and view (front, full360) the detector runs on every
converted 10 Hz frame (cached in results/E6/cache/<model>/<variant>/..., reused by E7); detection AP
is computed on the keyframes only, where GT exists:
* front: detector crop `azimuth` (|azimuth| <= 39.75 deg); GT of the evaluated classes and predictions
  whose box center lies outside that wedge are dropped (ignore regions are kept);
* full360: detector crop `none`, nothing dropped. The KITTI models' point cloud range covers x >= 0
  only, so the rear half of the scene is never detected.
AP40 with the repo's DetectionEvaluator (experiments.lib.repo_eval, camera filter off), 3D and BEV
IoU, per class and per distance bin (experiments.lib.distance_bins). One model per process
(--set run_models=[<name>]): detection.detector merges every model config into OpenPCDet's global cfg.
"""
from __future__ import annotations

import gc
import json

import numpy as np

from detection.fov import AZIMUTH_THETA_DEG, azimuth_mask, describe
from evaluation.ground_truth import EVAL_CLASSES
from experiments.lib import repo_eval as re_
from experiments.lib.config import base_parser, load_config
from experiments.lib.distance_bins import evaluate_bins
from experiments.lib.paths import NUSCENES_MINI_CONVERTED, PROJECT_ROOT
from experiments.lib.results_io import finish_run, log_start, start_run
from experiments.lib.tracking_eval import (
    RAW_THRESHOLD,
    cache_meta,
    detect_sequence,
    detection_cache,
)
from ingestion.calibration import Calibration
from ingestion.loader import parse_tracking_labels


def scene_info(variant: str) -> dict[str, dict]:
    d = NUSCENES_MINI_CONVERTED / variant / "frames"
    if not d.is_dir():
        raise SystemExit(f"{d} not found; run python -m experiments.run_convert_nuscenes first")
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("*.json"))}


def in_wedge(boxes) -> np.ndarray:
    if not boxes:
        return np.zeros(0, dtype=bool)
    return azimuth_mask(np.array([b.center for b in boxes]), AZIMUTH_THETA_DEG)


def view_frames(variant: str, scene: str, info: dict, dets: list, view: str) -> list[re_.EvalFrame]:
    """EvalFrames of the keyframes of one scene, restricted to the view."""
    root = NUSCENES_MINI_CONVERTED / variant / "training"
    calib = Calibration.from_file(root / "calib" / f"{scene}.txt")
    labels = parse_tracking_labels(root / "label_02" / f"{scene}.txt")
    out = []
    for fr in info["frames"]:
        if not fr["is_key_frame"]:
            continue
        f = fr["frame"]
        gt = re_.gt_objects(labels.get(f, []), calib)
        preds = list(dets[f])
        if view == "front":
            ev = [o for o in gt if o.label in EVAL_CLASSES]
            keep = {id(o) for o, k in zip(ev, in_wedge([o.box for o in ev])) if k}
            gt = [o for o in gt if o.label not in EVAL_CLASSES or id(o) in keep]
            preds = [p for p, k in zip(preds, in_wedge(preds)) if k]
        out.append(re_.EvalFrame(f"{scene}/{f}", gt, [re_.Prediction(b) for b in preds], calib))
    return out


def ap_summary(frames: list, classes: tuple, bins: list, kinds: list) -> dict:
    out = {}
    for kind in kinds:
        variant = {**re_.REPO_DEFAULT, "fov_filter": False, "iou": kind}
        per_class = re_.evaluate(frames, variant, classes=classes)
        out[kind] = {c: {"AP40": per_class[c]["AP40"], "num_gt": per_class[c]["num_gt"],
                         "precision@0.5": per_class[c]["precision"], "recall@0.5": per_class[c]["recall"],
                         "by_distance": {b: {"AP40": v["AP40"], "num_gt": v["num_gt"]}
                                         for b, v in evaluate_bins(frames, bins, c, variant).items()}}
                     for c in classes}
    return out


def main() -> None:
    parser = base_parser(__doc__)
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    exp = cfg["experiment_id"]
    if len(cfg["run_models"]) != 1:
        # detection.detector merges each model's YAML into OpenPCDet's global cfg, so a second model in
        # the same process inherits keys of the first (seen: voxel_rcnn_car built with PV-RCNN's PFE)
        raise SystemExit("one model per process: --set run_models=[<name>]")
    infos ={v: scene_info(v) for v in cfg["variants"]}
    scenes = sorted(infos[cfg["variants"][0]])
    run = start_run(exp, cfg, seed=cfg["seed"], tag="e6_nuscenes_detection", dataset="nuscenes_mini",
                    split="all 10 scenes (no tuning)", model="+".join(cfg["run_models"]),
                    detector_fov={k: v["crop"] for k, v in cfg["views"].items()})
    log_start(run)

    results, timing = {}, {}
    for name in cfg["run_models"]:
        m = cfg["models"][name]
        cfg_file, weights = PROJECT_ROOT / m["cfg"], PROJECT_ROOT / m["weights"]
        classes = ("Car",) if name in cfg["car_only_models"] else EVAL_CLASSES
        results[name], timing[name] = {}, {}
        for view, vcfg in cfg["views"].items():
            crop = vcfg["crop"]
            resolved = describe(crop)
            holder = {}

            def make_detector(crop=crop, holder=holder, cfg_file=cfg_file, weights=weights):
                if "d" not in holder:
                    from detection.detector import (
                        Detector,  # heavy import, only when detecting
                    )
                    holder["d"] = Detector(cfg_file=cfg_file, checkpoint=weights, score_threshold=RAW_THRESHOLD, fov=crop)
                return holder["d"]

            for variant in cfg["variants"]:
                frames, seconds, n_frames = [], 0.0, 0
                for s in scenes:
                    meta = cache_meta(cfg_file, weights, resolved, split=f"nuscenes_mini_{variant}")
                    dets, sec = detect_sequence(make_detector, s, detection_cache(exp, f"{name}/{variant}", resolved, s),
                                                meta, root=NUSCENES_MINI_CONVERTED / variant)
                    if sec is not None:
                        seconds += sec
                        n_frames += len(dets)
                    if "d" in holder:
                        assert holder["d"].last_fov in (None, crop), (holder["d"].last_fov, crop)
                    frames += view_frames(variant, s, infos[variant][s], dets, view)
                res = ap_summary(frames, classes, cfg["distance_bins"], cfg["iou"])
                results[name].setdefault(variant, {})[view] = res
                timing[name][f"{variant}/{view}"] = {"seconds": seconds, "frames_detected": n_frames,
                                                    "ms_per_frame": 1000 * seconds / n_frames if n_frames else None}
                ap = "  ".join(f"{c} {res['3d'][c]['AP40']:6.2f}/{res['bev'][c]['AP40']:6.2f}" for c in classes)
                print(f"  {name:15s} {variant:7s} {view:7s} AP40 3D/BEV: {ap}  "
                      f"({n_frames} frames detected, {seconds:.0f} s)", flush=True)
            holder.clear()
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except ImportError:
                pass

    scenes_meta = {s: {"split": infos[cfg["variants"][0]][s]["split"],
                       "n_frames": infos[cfg["variants"][0]][s]["n_frames"],
                       "n_keyframes": infos[cfg["variants"][0]][s]["n_keyframes"]} for s in scenes}
    path = finish_run(run, metrics={
        "scenes": scenes_meta, "azimuth_theta_deg": AZIMUTH_THETA_DEG, "results": results,
        "note": "no training, no tuning; AP on keyframes only; full360: KITTI point cloud range covers x >= 0 only",
        "ap_scale": "AP40 as returned by evaluation.detection_metrics (repo metric)"},
        timing={"detection": timing, "unit": "seconds of Detector.predict over all frames detected in this run "
                                             "(0 when read from the cache)"},
        notes="E6 cross-dataset detection, ADR 0035")
    print(f"result: {path}")


if __name__ == "__main__":
    main()
