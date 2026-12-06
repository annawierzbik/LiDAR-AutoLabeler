"""E1 detection baseline on KITTI object val (3769 frames) with the system's Detector wrapper.

    python -m experiments.run_e1_detection --config experiments/configs/E1_detection.yaml

Predictions: detection.detector.Detector (the path used for tracking and annotation) with the
config's crop (auto = camera on KITTI), raw score threshold 0.1, converted to OpenPCDet det_annos.
Reported on the same predictions:
  * official KITTI AP R40 (OpenPCDet's eval.py), 3D and BEV, Easy / Moderate / Hard: KITTI
    difficulty filtering applied (height, occlusion, truncation); IoU 0.7 Car, 0.5 Ped/Cyc;
  * the repo metric (experiments/lib/repo_eval.py REPO_DEFAULT, verified against eval.py in E0):
    AP40, precision and recall at the score threshold, 3D and BEV, **no difficulty filtering**
    (every labelled object of the class is ground truth; DontCare/Misc/Person etc. are ignore
    regions; predictions outside the camera FOV are dropped);
  * Car AP40 (repo metric) by GT distance bins (experiments/lib/distance_bins.py for how objects
    and predictions outside a bin are handled);
  * detections per frame and detector time per frame.
Predictions are cached in results/<experiment_id, default E1>/cache/<model>/val_<crop>.pkl with their settings (ADR 0028).
"""
from __future__ import annotations

import pickle
import time

import numpy as np

from experiments.lib import kitti_eval as ke
from experiments.lib import repo_eval as re_
from experiments.lib.config import base_parser, load_config
from experiments.lib.distance_bins import evaluate_bins
from experiments.lib.paths import KITTI_OBJECT_ROOT, PROJECT_ROOT, cache_dir
from experiments.lib.results_io import finish_run, log_start, start_run
from experiments.lib.tracking_eval import cache_meta
from experiments.run_e1_tracking import time_stats
from experiments.run_metric_crosscheck import build_val_frames
from verification import cache as cache_meta_lib

TRAINING = KITTI_OBJECT_ROOT / "training"
CLASSES = ("Car", "Pedestrian", "Cyclist")


def detect_val(model: dict, fov: str, threshold: float, infos: list[dict]) -> tuple[list[dict], list[float], str]:
    """(det_annos in infos order, detector seconds per frame, resolved crop)."""
    import torch
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    from pcdet.utils.calibration_kitti import Calibration as PcdetCalibration

    from detection.detector import Detector
    from detection.fov import describe
    from ingestion.frame import Frame
    from ingestion.loader import parse_calib_file

    det = Detector(cfg_file=PROJECT_ROOT / model["cfg"], checkpoint=PROJECT_ROOT / model["weights"],
                   score_threshold=threshold, fov=fov)
    names, annos, seconds = det.class_names, [], []
    for info in infos:
        fid = info["point_cloud"]["lidar_idx"]
        pts = np.fromfile(TRAINING / "velodyne" / f"{fid}.bin", dtype=np.float32).reshape(-1, 4)
        frame = Frame("val", int(fid), pts, calib=parse_calib_file(TRAINING / "calib" / f"{fid}.txt"))
        h, w = info["image"]["image_shape"]
        t0 = time.perf_counter()
        boxes = det.predict(frame, image_size=(int(w), int(h)))
        seconds.append(time.perf_counter() - t0)
        pred = {"pred_boxes": torch.tensor(np.array([b.to_array() for b in boxes]).reshape(-1, 7), dtype=torch.float32),
                "pred_scores": torch.tensor([b.score for b in boxes], dtype=torch.float32),
                "pred_labels": torch.tensor([names.index(b.label) + 1 for b in boxes], dtype=torch.long)}
        batch = {"calib": [PcdetCalibration(TRAINING / "calib" / f"{fid}.txt")],
                 "image_shape": torch.tensor(np.array([info["image"]["image_shape"]])), "frame_id": np.array([fid])}
        annos += KittiDataset.generate_prediction_dicts(batch, [pred], names)
    resolved = describe(det.last_fov)
    del det
    torch.cuda.empty_cache()
    return annos, seconds, resolved


def summary(s: dict) -> dict:
    return {"AP40": 100 * s["AP40"], "precision": s["precision"], "recall": s["recall"], "num_gt": s["num_gt"]}


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args.config, args.overrides)
    model = cfg["models"][cfg["model"]]
    fov = "camera" if cfg["detector_fov"] == "auto" else cfg["detector_fov"]   # every val frame has a calibration
    exp = cfg.get("experiment_id", "E1")
    run = start_run(exp, cfg, seed=cfg["seed"], tag=f"detection_val_{cfg['model']}", dataset="kitti_object",
                    split="val", model=cfg["model"], weights=PROJECT_ROOT / model["weights"], detector_fov=fov)
    print(f"start: {log_start(run)}")
    infos = ke.load_infos("val")
    if cfg.get("max_frames"):                      # smoke tests only; the result says so in its config
        infos = infos[: int(cfg["max_frames"])]
    meta = cache_meta(PROJECT_ROOT / model["cfg"], PROJECT_ROOT / model["weights"], fov,
                      score_threshold=cfg["score_threshold"], split="val")
    path = cache_dir(exp) / cfg["model"] / f"val_{fov}{'_first' + str(len(infos)) if cfg.get('max_frames') else ''}.pkl"
    cached = pickle.loads(path.read_bytes()) if path.is_file() else None
    if cached and not cache_meta_lib.differences(cached["meta"], meta) and len(cached["annos"]) == len(infos):
        annos, seconds, source = cached["annos"], cached["seconds_per_frame"], f"cache {path.name}"
    else:
        if cached:
            print(f"    cache: {path.name} made with other settings ({cache_meta_lib.differences(cached['meta'], meta)})")
            path = cache_meta_lib.keyed_path(path, meta)
        annos, seconds, resolved = detect_val(model, fov, cfg["score_threshold"], infos)
        assert resolved == fov, (resolved, fov)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps({"meta": meta, "annos": annos, "seconds_per_frame": seconds}))
        source = "detected"
    print(f"  {len(annos)} frames, {source}, detector {time_stats(seconds).get('median_ms', float('nan')):.1f} ms/frame (median)")

    t0 = time.perf_counter()
    gt_annos, det_annos = ke.align_to_infos(annos, infos)
    _, official = ke.official_eval(gt_annos, det_annos)
    frames = build_val_frames(infos, det_annos)
    repo = {kind: {c: summary(v) for c, v in re_.evaluate(frames, {**re_.REPO_DEFAULT, "iou": kind}).items()}
            for kind in ("3d", "bev")}
    bins = {kind: {b: summary(v) for b, v in evaluate_bins(frames, cfg["distance_bins"], "Car", {"iou": kind}).items()}
            for kind in ("3d", "bev")}
    eval_s = time.perf_counter() - t0
    n_raw = np.array([len(a["score"]) for a in annos])
    n_thr = np.array([int((a["score"] >= cfg["eval_threshold"]).sum()) for a in annos])
    metrics = {
        "official_R40": ke.r40_table(official),
        "official_note": "KITTI difficulty filtering (Easy/Moderate/Hard), OpenPCDet eval.py",
        "repo": repo,
        "repo_note": "no difficulty filtering; ignore regions and camera-FOV filter as REPO_DEFAULT; "
                     "precision/recall at score >= 0.5 (DetectionEvaluator.summary default)",
        "car_distance_bins": bins,
        "distance_bins_m": cfg["distance_bins"],
        "detections": {"frames": len(annos), "per_frame_raw_mean": float(n_raw.mean()),
                       f"per_frame_score_ge_{cfg['eval_threshold']}_mean": float(n_thr.mean())},
        "time_detector": time_stats(seconds), "detections_from": source,
    }
    out = finish_run(run, metrics=metrics, timing={"detector_s_total": sum(seconds), "evaluation_s": eval_s},
                     notes="Detector wrapper on KITTI object val; detector time without reading the file")
    r = metrics["official_R40"]
    print("official R40 3D moderate:", {c: round(r[c]["3d"]["moderate"], 2) for c in CLASSES})
    print("repo AP40 3D:", {c: round(repo["3d"][c]["AP40"], 2) for c in CLASSES})
    print("Car AP40 3D by distance:", {b: round(v["AP40"], 2) for b, v in bins["3d"].items()})
    print(f"result: {out}")


if __name__ == "__main__":
    main()
