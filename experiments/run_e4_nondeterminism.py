"""E4: how much the detector output changes between identical runs (clean_666, one clean sequence).

    python -m experiments.run_e4_nondeterminism --config experiments/configs/E4_nondeterminism.yaml

In one process, the sequence is detected several times with the settings of the config's `runs`
(cuDNN benchmark on = what start_run sets by default, or deterministic cuDNN). Every run is compared
with the first run and with the cached detections of the E4 tracking run (another process): frames
that differ, boxes without an exact counterpart, the largest coordinate / score difference of boxes
paired by order, and after the default tracker at threshold 0.5 the CLEAR MOT counts. GPU job.
"""
from __future__ import annotations

import time

import numpy as np

from detection.fov import sequence_mode
from experiments.lib.config import base_parser, load_config
from experiments.lib.paths import KITTI_TRACKING_ROOT, PROJECT_ROOT
from experiments.lib.results_io import finish_run, log_start, start_run
from experiments.lib.splits import check_model_sequences
from experiments.lib.tracking_eval import (
    RAW_THRESHOLD,
    cache_meta,
    detection_cache,
    evaluate_sequences,
    load_cached_detections,
)
from ingestion.sequence import SequenceLoader


def box_key(b) -> tuple:
    return (*b.to_array().tolist(), b.label, float(b.score))


def compare(a: list[list], b: list[list]) -> dict:
    """Differences between two detection lists of the same frames."""
    frames_diff = boxes_only_a = boxes_only_b = count_diff = 0
    max_coord = max_score = 0.0
    for fa, fb in zip(a, b, strict=True):
        ka, kb = sorted(map(box_key, fa)), sorted(map(box_key, fb))
        if ka != kb:
            frames_diff += 1
        sa, sb = set(ka), set(kb)
        boxes_only_a += len(sa - sb)
        boxes_only_b += len(sb - sa)
        count_diff += len(fa) != len(fb)
        if len(fa) == len(fb) and fa:
            pa = np.array([x.to_array() for x in sorted(fa, key=lambda x: -x.score)])
            pb = np.array([x.to_array() for x in sorted(fb, key=lambda x: -x.score)])
            max_coord = max(max_coord, float(np.abs(pa - pb).max()))
            max_score = max(max_score, float(np.abs(np.sort([x.score for x in fa]) - np.sort([x.score for x in fb])).max()))
    return {"frames": len(a), "frames_differ": frames_diff, "boxes": sum(map(len, a)),
            "boxes_without_exact_counterpart": [boxes_only_a, boxes_only_b], "frames_box_count_differs": count_diff,
            "max_abs_coord_diff_same_count_frames": max_coord, "max_abs_score_diff_same_count_frames": max_score}


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args.config, args.overrides)
    import torch

    from detection.detector import Detector

    seq = cfg["sequence"]
    check_model_sequences(cfg["model"], [seq], cfg.get("full_train_models"), cfg.get("clean_sequences"))
    model = cfg["models"][cfg["model"]]
    cfg_file, weights = PROJECT_ROOT / model["cfg"], PROJECT_ROOT / model["weights"]
    loader = SequenceLoader(KITTI_TRACKING_ROOT, "training", seq)
    fov = sequence_mode(loader, cfg["detector_fov"])
    run = start_run("E4", cfg, seed=cfg["seed"], tag=f"nondeterminism_{cfg['model']}", dataset="kitti_tracking",
                    split="custom", model=cfg["model"], weights=weights, detector_fov=fov)
    log_start(run)
    frames = [loader[i] for i in range(len(loader))]
    outputs, settings = [], []
    for spec in cfg["runs"]:
        det_flag = bool(spec["cudnn_deterministic"])
        torch.backends.cudnn.deterministic = det_flag
        torch.backends.cudnn.benchmark = not det_flag
        torch.manual_seed(cfg["seed"])
        detector = Detector(cfg_file=cfg_file, checkpoint=weights, score_threshold=RAW_THRESHOLD, fov=cfg["detector_fov"])
        t0 = time.perf_counter()
        outputs.append([detector.predict(f) for f in frames])
        settings.append({"cudnn_deterministic": det_flag, "cudnn_benchmark": not det_flag,
                         "seconds": time.perf_counter() - t0})
        del detector
        torch.cuda.empty_cache()
        print(f"  run {len(outputs)}: {settings[-1]}  boxes {sum(map(len, outputs[-1]))}")

    cached, used, reasons = load_cached_detections(detection_cache(cfg["cache_experiment"], cfg["model"], fov, seq),
                                                   cache_meta(cfg_file, weights, fov), len(loader))
    trk = cfg["tracking"]

    def mot(dets):
        return evaluate_sequences([seq], {seq: dets}, trk["threshold"], trk.get("tracker", {}), trk["match_iou"])["pooled_tracking"]

    mots = [mot(o) for o in outputs]
    pairs = {}
    for i in range(1, len(outputs)):
        pairs[f"run1_vs_run{i + 1}"] = compare(outputs[0], outputs[i])
    if cached is not None:
        mots_cache = mot(cached)
        for i in range(len(outputs)):
            pairs[f"cache_vs_run{i + 1}"] = compare(cached, outputs[i])
    for k, v in pairs.items():
        print(f"  {k:16s} frames differ {v['frames_differ']:4d}/{v['frames']}  boxes w/o exact counterpart "
              f"{v['boxes_without_exact_counterpart']}  count differs in {v['frames_box_count_differs']} frames  "
              f"max coord diff {v['max_abs_coord_diff_same_count_frames']:.2e}  max score diff {v['max_abs_score_diff_same_count_frames']:.2e}")
    keys = ("num_matches", "false_positives", "false_negatives", "id_switches", "MOTA")
    for i, m in enumerate(mots):
        print(f"  run{i + 1} CLEAR MOT " + ", ".join(f"{k} {m[k]}" for k in keys))
    if cached is not None:
        print("  cache CLEAR MOT " + ", ".join(f"{k} {mots_cache[k]}" for k in keys))
    path = finish_run(run, metrics={"sequence": seq, "runs": settings, "pairs": pairs,
                                    "clear_mot": {f"run{i + 1}": m for i, m in enumerate(mots)}
                                    | ({"cache": mots_cache, "cache_file": used.name} if cached is not None else {}),
                                    "cache_reasons": reasons},
                      notes="detector run repeatedly on the same frames; differences = nondeterminism")
    print(f"result: {path}")


if __name__ == "__main__":
    main()
