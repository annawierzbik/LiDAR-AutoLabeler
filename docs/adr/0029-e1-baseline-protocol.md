# 0029 E1 baseline protocol: model, metrics reused, distance bins, run records

Status: accepted

## Decision
- **Model.** Main results of E1-E5 use `clean_666` with the camera crop on the v2 split; `zoo` and
  `full_666` only as a reference on the 7 clean sequences (E0 leakage control,
  `experiments/README.md` "Model choice for E1-E5").
- **Tracking metric.** CLEAR MOT from `evaluation/tracking_metrics.py`, reused unchanged: 3D IoU,
  matches only within a class, a GT keeps last frame's track while IoU >= `match_iou`, remaining
  pairs matched greedily by IoU (CLEAR MOT uses an optimal assignment there; the greedy step can
  differ only when one GT/track has several candidates above the threshold; quantified in E1 before
  the thesis numbers are frozen), MOTP = mean 3D IoU of the matches (higher is better), MT >= 80 %,
  ML <= 20 % of a GT track's frames. `match_iou` is a config parameter (default 0.3, as
  `scripts/evaluate_all.py`). py-motmetrics is not installed and is not needed for this.
- **Distance bins** (`experiments/lib/distance_bins.py`): distance = horizontal distance of the box
  center from the LiDAR; GT outside the bin becomes an ignore region, predictions outside the bin
  are removed. A prediction and its GT on different sides of a boundary give a miss in the GT's bin.
- **Run records.** `results_io.log_start` writes `<run_id>.start.json` (git commits, nvidia-smi,
  shared resources, config) before a run works; `load_results` skips these files.
- **Timing in E1** is per frame: `Detector.predict` without reading the file, `Tracker.update`
  alone. It is stored with the cached detections so a run from the cache still reports it. E5 does
  the full timing (cold/warm, export).

## Consequences
- Code version `experiments-v2.3`. Tests: `tests/test_experiments/test_e1.py`.
