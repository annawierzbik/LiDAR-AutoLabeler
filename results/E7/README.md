# E7: tracker and annotator effort on nuScenes v1.0-mini (no training, no tuning)

ADR 0035. Code `e0c7871` (not dirty), CPU only, `python -m experiments.run_e7_nuscenes_tracking --config
experiments/configs/E7_nuscenes_tracking.yaml`. Result `20261208-230846_e7_nuscenes_tracking_3d1580.json`.

**Effort is computed on the 2 Hz keyframes. The annotation unit of the effort models is the keyframe
sequence: MAX_GAP = 3 keyframes = 1.5 s (on KITTI 3 frames at 10 Hz = 0.3 s), and the tool's initial gap
filling runs on the keyframes. Effort numbers on nuScenes are therefore not directly comparable with
KITTI.** (The same note is in the result file: `metrics.effort_note`.)

* Detections: E6 cache, `aligned` points, detector crop `azimuth`; nothing detected here.
* Tracker on every 10 Hz frame (1993 frames): max_age and min_hits count 10 Hz frames (max_age 5 = 0.5 s,
  3 = 0.3 s; min_hits 3 = 0.3 s). CLEAR MOT (match IoU 0.3) and effort v1 / v2 / v2.1 (KITTI thresholds,
  unit weights) on the 404 keyframes of all 10 scenes.
* View: front wedge |azimuth| <= 39.75 deg for GT of the evaluated classes and for tracks (box center);
  ignore regions kept.
* Configurations of the frozen plan, unchanged: a = score threshold 0.6, min_hits 3, max_age 5;
  c = 0.5 / 3 / 3. Main model clean_666; SECOND and PV-RCNN descriptive only, nothing chosen.
* Subsets: all three classes; Car (GT and tracks of other classes dropped); Car by distance of the box
  center from the LiDAR. In a bin, CLEAR MOT turns Car GT outside the bin into ignore regions and drops
  Car tracks outside it (as AP in `distance_bins.py`); the effort models have no ignore regions, so there
  Car GT and Car tracks outside the bin are dropped.

## MOTA [%] / IDS / effort v2.1 ratio (pooled over the 10 scenes)

| model | config | all classes | Car | Car 0-20 m | Car 20-40 m | Car 40+ m |
|---|---|---|---|---|---|---|
| clean_666 | a | 6.93 / 9 / 1.013 | 11.59 / 9 / 1.022 | 41.46 / 2 / 0.966 | 5.40 / 5 / 1.044 | -0.65 / 0 / 1.008 |
| clean_666 | c | 5.42 / 17 / 1.026 | 9.07 / 17 / 1.043 | 30.62 / 3 / 0.985 | 6.24 / 9 / 1.079 | -1.94 / 0 / 1.020 |
| SECOND | a | 12.17 / 8 / 0.984 | 20.00 / 8 / 0.974 | 64.23 / 1 / 0.674 | 11.64 / 4 / 1.054 | -0.43 / 0 / 1.005 |
| SECOND | c | 12.71 / 14 / 1.001 | 20.78 / 11 / 0.999 | 67.48 / 2 / 0.678 | 12.12 / 6 / 1.092 | -1.08 / 0 / 1.013 |
| PV-RCNN | a | 5.35 / 15 / 1.005 | 7.27 / 14 / 1.005 | 7.86 / 2 / 0.780 | 11.64 / 5 / 1.082 | 0.00 / 0 / 1.000 |
| PV-RCNN | c | 4.06 / 24 / 1.022 | 4.74 / 21 / 1.032 | -1.63 / 2 / 0.807 | 10.92 / 11 / 1.119 | 0.00 / 0 / 1.000 |

GT in the view (keyframe boxes / tracks): all 2786 / 373, Car 1665 / 232, Car 0-20 m 369 / 106,
20-40 m 833 / 187, 40+ m 463 / 136. Ratio = assisted cost / manual baseline (manual keys: all 1853,
Car 1113); above 1 the predictions cost more than drawing from scratch.

## Reading
* MOTA is low because of misses: clean_666 a, all classes, FN 2539 of 2786 GT boxes (recall 0.09),
  FP 45. Only near cars are found (Car 0-20 m recall 0.51).
* Effort v2.1 is about 1 everywhere except Car 0-20 m (clean_666 0.97, SECOND 0.67, PV-RCNN 0.78).
  At 40+ m there are (almost) no tracks: ratio 1.000 = everything drawn by hand.
* PV-RCNN, Car 0-20 m: recall 0.75 but 246 FP (precision 0.53, config a), so MOTA is low while its
  effort ratio is below 1 (false tracks cost one delete each, missed cars many key boxes).
* c vs a for clean_666: more FP (130 vs 45) and more IDS (17 vs 9), higher effort ratio.

Other numbers (FP, FN, FRAG, recall, precision, effort v1 / v2, per scene) are in the result file.
