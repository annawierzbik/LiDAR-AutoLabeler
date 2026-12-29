# E4 result files

Written in `C:\Users\aniaw\LiDAR-AutoLabeler-exp\results\E4\` and copied here unchanged. Caches and
per-sequence CSVs are not committed. Protocol: ADR 0033; model sources and checksums:
`experiments/configs/model_zoo_sources.yaml`.

**Limitation.** SECOND, PV-RCNN, Voxel R-CNN (Car only) and PointPillars `zoo` were trained on the
full KITTI object train split, which overlaps 14 tracking sequences. They are evaluated only on
KITTI object val and on the 7 clean tracking sequences (0001 0004 0007 0008 0015 0019 0020), never
on the other 14 (`check_model_sequences`).

**Sequence 0019 is in the test split of the v2 tracking split.** It is one of the 7 clean
sequences, so the tracking runs and the threshold sweep include it. Nothing was tuned or chosen on
these sequences: default tracker, threshold 0.5; the best points of the sweep are oracle upper
bounds, reported, never used for a choice.

| files | tag | what it is |
|---|---|---|
| `*_detection_val_<model>_*.json` (5) | v2.7 | KITTI val: official R40, repo AP40, Car AP by distance, detector time |
| `*_tracking_<model>_*.json` (5) | v2.7 | 7 clean sequences, threshold 0.5, default tracker; all classes and Car only |
| `*_threshold_sweep_<model>_*.json` (5) | v2.9 | 7 clean sequences, thresholds 0.3 ... 0.9: MOTA and effort v2.1 (all classes, Car only), oracle points; descriptive |
| `20261206-135243_nondeterminism_clean_666_50f109.json` | v2.9 | clean_666 on 0001 detected 4 times (2 x cuDNN benchmark, 2 x deterministic) and compared with the E4 cache |

At threshold 0.5 (7 clean sequences, effort v2.1 = ADR 0034):

| model | MOTA all | IDS | effort v2.1 | MOTA Car | effort v2.1 Car |
|---|---|---|---|---|---|
| clean_666 | 49.94 | 95 | 0.6807 | 58.31 | 0.6567 |
| zoo | 54.44 | 86 | 0.6515 | 59.51 | 0.6572 |
| SECOND | 55.20 | 114 | 0.6393 | 60.26 | 0.6306 |
| PV-RCNN | 43.50 | 52 | 0.6485 | 55.70 | 0.6478 |
| Voxel R-CNN (Car) | 34.08 | 32 | 0.7850 | 53.36 | 0.6699 |

Sequence 0019 is part of these numbers (test split of v2; nothing tuned on it).

Nondeterminism: two runs with cuDNN benchmark (as all experiment runs) were identical to each
other and to the cache from an earlier process; deterministic cuDNN changed every frame slightly
(largest score difference 0.006), the raw box count in 24 of 443 frames and, after tracking,
one false positive. A later process differed from the caches in the 6th-7th digit of every
frame without changing any count on 0001; see `results/E1/README.md`.

## ADR 0043: recomputed 2026-12-28/29 (`experiments-v2.15`)

Scans and labels are now paired by the frame number from the file name; KITTI 0001 has no scans
177-180, so its labels were shifted by 4 frames from frame 177 on. Recomputed on CPU from the cache, code
`a73f8e9`, new run ids, the files above stay as they were. Only 0001 changes. Old -> new for every value:
`results/ADR0043/` (README, compare.json).

Tracking `9e2516` (second), `34529a` (pv_rcnn), `adda6d` (voxel_rcnn_car), `64699f` (clean_666), `d3bf38` (zoo);
threshold sweeps `ec925a` (clean_666), `6d0793` (zoo), `cc8f0e` (second), `cee517` (pv_rcnn), `2bd351`
(voxel_rcnn_car). Oracle thresholds unchanged except SECOND, Car: MOTA 0.5 -> 0.4, effort v2.1 0.8 -> 0.7.
The sweep script runs all models in one call; the queue called it five times, the four identical extra
sets stay out of the repo. Not recomputed: nondeterminism `50f109` (needs the GPU).
