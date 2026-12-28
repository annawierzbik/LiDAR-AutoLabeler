# Notes: short analyses on saved results

CPU only, no detector runs, no change to application code. Each note is one script in
`experiments/` writing one JSON (and CSV) here; the numbers below are copied from those files.

| file | script | what it is |
|---|---|---|
| `ap_openpcdet_crosscheck.json` | `experiments/run_notes_ap_openpcdet.py` | repo AP40 vs OpenPCDet eval.py R40, clean_666, KITTI val, no difficulty levels |
| `dev_sequences.json`, `dev_sequences.csv` | `experiments/run_notes_dev_sequences.py` | GT composition of the dev sequences and E1's FN / FP / IDS; why 0001 and 0013 have low MOTA |

Inputs: the E1 prediction caches of clean_666 (`LiDAR-AutoLabeler-exp/results/E1/cache/clean_666/`:
`val_camera.pkl`, the predictions of `results/E1/20261205-160657_detection_val_clean_666_d23a49.json`;
`fov_camera/<seq>.json`, those of `results/E1/20261205-160436_tracking_clean_666_3115f2.json`), the
KITTI labels, and, for the point counts only, the KITTI tracking LiDAR scans.
`git_commit` in each JSON is the commit the script ran on; the scripts themselves were committed with these files.

## 1. Repo AP40 vs OpenPCDet, without difficulty levels

OpenPCDet's `eval.py` has no mode without difficulty levels: `clean_data()` always applies the KITTI
limits on occlusion, truncation and 2D box height. The comparison is still possible without changing
OpenPCDet. The limits are switched off through the evaluator's input: every GT gets occluded = 0 and
truncated = 0, and every GT and detection gets a 2D box 1000 px high. All three difficulties then give
identical numbers, which was checked. The 2D box is not used anywhere else in the 3D / BEV metrics:
DontCare regions only enter the 2D bbox metric. The GT counts are equal on both sides (Car 14385,
Pedestrian 2280, Cyclist 893). Same 3769 predictions as E1; repo Car 3D 65.01 and official Car 3D
Moderate 78.26 reproduce `d23a49`.

The repo side was run under three sets of rules:

* **repo default**: what the application reports. Ignore classes are Van / Truck / Tram / Person_sitting / Misc at IoU 0.3, and detections outside the camera FOV are dropped.
* **aligned**: OpenPCDet's rules without difficulty. Van is ignored for Car and Person_sitting for Pedestrian, at the class IoU threshold, with no FOV filter.
* **aligned, 41-point sampling**: the same as aligned, but AP uses OpenPCDet's recall sampling (`get_thresholds`, 41 score thresholds).

The table gives AP in %, with the repo value's difference from OpenPCDet in brackets.

| class | metric | OpenPCDet R40 | repo default | aligned | aligned, 41-point |
|---|---|---:|---:|---:|---:|
| Car | 3D | 67.40 | 65.01 (-2.38) | 66.35 (-1.04) | 67.15 (-0.25) |
| Car | BEV | 80.93 | 78.54 (**-2.39**) | 78.74 (**-2.19**) | 79.63 (**-1.29**) |
| Pedestrian | 3D | 38.74 | 38.65 (-0.08) | 38.61 (-0.12) | 38.68 (-0.06) |
| Pedestrian | BEV | 44.24 | 44.17 (-0.07) | 44.16 (-0.08) | 44.24 (-0.01) |
| Cyclist | 3D | 48.72 | 48.55 (-0.17) | 48.50 (-0.22) | 48.58 (-0.14) |
| Cyclist | BEV | 53.27 | 52.54 (-0.73) | 52.37 (-0.90) | 52.56 (-0.71) |

**Largest difference.** With the rules the application uses, the gap is 2.39 pp (Car BEV); with
OpenPCDet's rules it is 2.19 pp (Car BEV). The repo is always lower. Every difference is ≤ 0.90 pp
for Pedestrian and Cyclist, and above 1 pp only for Car.

**Where the Car gap comes from.** For Car 3D, most of the difference comes from the rules: the ignore
classes (−2.38 → −1.04) and the recall sampling (→ −0.25). For Car BEV, 1.29 pp remain after both are
aligned. These are differences that the rules cannot remove (listed in
`experiments/lib/repo_eval.py`):

* matching order and `>=` vs `>` at the threshold;
* the treatment of a GT matched only by a detection that the evaluator drops;
* the IoU implementations, which differ by up to 0.035 in BEV (E0, `metric_crosscheck`) near the Car threshold of 0.7.

This note does not separate these causes.

## 2. Dev sequences 0001 and 0013 (MOTA 13.1 % and 7.0 % in E1)

The GT set is the one E1's tracking evaluation uses: Car / Pedestrian / Cyclist, one entry per
object and frame. Per sequence it is equal to E1's `gt_objects`, which was checked.

* **Distance**: the BEV distance of the box center from the LiDAR.
* **Points**: LiDAR points inside the 3D box. The scan is matched to the labels by frame number; the 8 objects of 0001 in frames without a scan are left out of the median.
* **Occluded**: the KITTI label field (0 visible, 1 partly, 2 largely, 3 unknown).
* **Errors**: FN / FP / IDS come from E1 (clean_666, threshold 0.5, match at 3D IoU 0.3).

| sequence | frames | GT | Car / Ped / Cyc [%] | 0-20 / 20-40 / >40 m [%] | median points | occluded 0 / 1 / 2 / 3 [%] | MOTA [%] | FN | FP | IDS | FN / GT | FP / GT |
|---|---:|---:|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| **0001** | 443 | 2793 | 96 / 4 / 0 | 39 / 47 / 13 | 144 | 33 / 35 / 29 / 4 | 13.1 | 1422 | 1003 | 3 | 0.51 | 0.36 |
| 0004 | 314 | 943 | 87 / 7 / 6 | 22 / 35 / 43 | 34 | 45 / 46 / 7 / 1 | 64.7 | 308 | 25 | 0 | 0.33 | 0.03 |
| 0005 | 297 | 1414 | 90 / 0 / 10 | 5 / 41 / 54 | 37 | 68 / 26 / 5 / 1 | 50.6 | 658 | 37 | 3 | 0.47 | 0.03 |
| 0006 | 270 | 550 | 100 / 0 / 0 | 27 / 29 / 44 | 72 | 70 / 21 / 9 / 0 | 46.7 | 148 | 142 | 3 | 0.27 | 0.26 |
| 0007 | 800 | 2325 | 97 / 3 / 0 | 49 / 39 / 12 | 199 | 62 / 19 / 19 / 0 | 79.0 | 340 | 146 | 3 | 0.15 | 0.06 |
| 0008 | 390 | 1046 | 100 / 0 / 0 | 8 / 39 / 53 | 47 | 86 / 8 / 5 / 1 | 59.2 | 408 | 18 | 1 | 0.39 | 0.02 |
| 0012 | 78 | 249 | 58 / 26 / 16 | 16 / 36 / 48 | 30 | 87 / 10 / 3 / 0 | 56.2 | 84 | 23 | 2 | 0.34 | 0.09 |
| **0013** | 340 | 1221 | 5 / 76 / 19 | 69 / 30 / 1 | 121 | 85 / 12 / 3 / 1 | 7.0 | 804 | 332 | 0 | 0.66 | 0.27 |
| 0015 | 376 | 2188 | 41 / 34 / 25 | 45 / 39 / 16 | 80 | 56 / 35 / 8 / 1 | 41.4 | 1111 | 153 | 18 | 0.51 | 0.07 |
| 0016 | 209 | 3135 | 27 / 65 / 9 | 49 / 50 / 1 | 100 | 51 / 42 / 6 / 1 | 63.7 | 1000 | 111 | 26 | 0.32 | 0.04 |
| 0020 | 837 | 5497 | 100 / 0 / 0 | 31 / 46 / 23 | 95 | 48 / 30 / 19 / 3 | 63.2 | 1498 | 506 | 19 | 0.27 | 0.09 |
| other 9 (pooled) | 3571 | 17347 | 77 / 17 / 6 | 34 / 43 / 23 | 84 | 56 / 30 / 12 / 1 | 60.9 | 5555 | 1161 | 75 | 0.32 | 0.07 |

### 0001: scans and labels are paired off by 4 frames from frame 177

KITTI tracking 0001 has no LiDAR scans for frames 177-180; it is the only training sequence with a gap.
E1 (`experiments/lib/tracking_eval.evaluate_sequence`, and in the same way
`evaluation/runner.py`) pairs the i-th scan file with the labels of frame i. From index 177 on, the
scan of frame i+4 is therefore scored against the labels of frame i: 266 of 443 frames.

The point counts show the mismatch. In frames 181-300 the median number of points in a GT box is 122
with the scan of the same frame number and 23 with the scan E1 used, and 22 % of the boxes are empty
in E1's pairing. Re-scoring the cached E1 detections with E1's tracker parameters gives the following
(`alignment_check_0001`):

| pairing | MOTA [%] | FN | FP | IDS | GT |
|---|---:|---:|---:|---:|---:|
| by index (as E1, reproduced exactly) | 13.07 | 1422 | 1003 | 3 | 2793 |
| by frame number | 64.34 | 706 | 282 | 5 | 2785 |

With the correct pairing, the tracker sees the 4 missing frames as one step, and the 8 GT objects in
frames without a scan are not scored.

### What sets the two sequences apart

0001's low MOTA is mostly an artefact of the evaluation: with scans and labels paired by frame number,
its MOTA is 64.3 %. Its GT is ordinary (96 % Car, more occlusion than the rest: 29 % "largely
occluded" vs 12 %). 0013 is different: 95 % of its GT are pedestrians and cyclists, most of them
within 20 m, rarely occluded, and with many points (median 121). The detector does poorly on its
pedestrians (E1 Pedestrian AP40 23.0 %, recall 0.43, precision 0.28, against 63.5 % / 0.55 / 0.82 in
the similar sequence 0016). As a result 0013 has both the highest FN rate (0.66 per GT) and a high FP
rate (0.27 per GT), with no identity switches. The measured properties (distance, points, occlusion)
do not explain why the detector fails on 0013's pedestrians.

### Not corrected here

The pairing in `experiments/lib/tracking_eval.py` and `evaluation/runner.py` is evaluation logic and
was not changed. Every result that scores 0001 that way inherits the shift. E1's pooled dev MOTA
(51.5 %) is one of them.

A search for the index pairing (`labels.get(i ...)` over enumerated detections) also finds it in:

* `experiments/lib/variants.py`
* `experiments/run_e8_smoothing.py`
* `experiments/run_e10_hints.py`
* `experiments/run_metric_crosscheck.py`
* `scripts/select_study_fragments.py`
* `experiments/run_e6_*` and `experiments/run_e7_*` (nuScenes, not KITTI)

Which of their results include 0001 has not been checked. No other KITTI tracking training sequence
has a gap, so the test split and the user-study fragments (test sequences) are not affected.
