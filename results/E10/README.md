# E10: hints for objects the system missed (analysis only)

ADR 0039 (protocol committed before any run: `fe24a49`). System: clean_666, configuration (a) (score
0.6, min_hits 3, max_age 5), detections of the E1 cache. A **missed object** is a GT object (Car,
Pedestrian, Cyclist) that CLEAR MOT leaves unmatched in a frame; a **hint** is a point with a class; a
**hit** is a BEV center distance within the class tolerance (Car 2.0, Pedestrian 1.0, Cyclist 1.5 m),
one-to-one. Everything in the camera FOV (KITTI) or the front wedge +-39.75 deg (nuScenes). A false
hint inside a DontCare box is not counted (KITTI only; the count is reported). No UI, nothing exported.

## Runs

| run | split | code | result |
|---|---|---|---|
| dev grid + selection | KITTI dev v2, 11 sequences, 4354 frames | `fe24a49` | `20261210-212842_e10_hints_dev_fabc4f` (before ADR 0043; the test was frozen from it) |
| dev, recomputed (ADR 0043) | KITTI dev v2, 11 sequences, 4354 frames | `941673e` | `20261229-005252_e10_hints_dev_b8b710` (**dev numbers below**) |
| test, once, frozen plan `E10_frozen_test.yaml` | KITTI test v2, 10 sequences, 3650 frames | `0e30890` | `20261211-131805_e10_hints_test_49065e` |
| nuScenes, descriptive, frozen parameters | v1.0-mini, aligned, 10 scenes, 404 keyframes | `0e30890` | `20261211-132038_e10_hints_nuscenes_7a745c` |

Test command: `python -m experiments.run_e10_hints --config experiments/configs/E10_frozen_test.yaml
--final --frozen-from 20261210-212842_e10_hints_dev_fabc4f`. nuScenes: the same file with
`--set mode=nuscenes "nuscenes.models=[clean_666,second,e9_all_seed666]"` (one `--set`; a second
`--set` replaces the first). Neither the plan nor the code changed between dev and test (`0e30890`
differs from `398c921` only by the E9 results).

**Missed-object checks** (equal in every case):
* dev: 8156 = FN of E3 (a) on dev (`20261228-183746_e3_grid_thr0.6_mh3_ma5_ecbfb4`); 7944 in the view
  (before ADR 0043: 8835 / 8629, `a780e2`);
* test: 8722 = FN of (a) in the single test evaluation (`results/TEST/20261206-145141_final_test_d6bcdd`,
  `a_chosen`); 8557 in the view;
* nuScenes: 2539 / 2389 / 2161 = FN of (a), pooled, in E7 (`20261208-230846_e7_nuscenes_tracking_3d1580`,
  clean_666 and SECOND) and E9 (`20261210-232542_e7_nuscenes_tracking_06a062`, e9_all_seed666).

The ground plane was fitted on every KITTI frame (0 fallbacks).

## Dev: selection (budget <= 1 false hint per frame)

Run `b8b710` (after the ADR 0043 fix); the selection is the same as in `fabc4f`.

| source | budget 0.5 | budget 1 | budget 2 | range on dev |
|---|---|---|---|---|
| A, detections in [s_min, 0.6) | A s0.5 | **A s0.4** | A s0.3 | see table below |
| B, clusters (24 configurations) | none | none | none | 24.2 % at 8.7 false/frame ... 57.3 % at 19.7 |
| A+B (120 configurations) | none | none | none | 34.8 % at 8.8 false/frame ... 81.1 % at 27.8 |

Best source at budget 1: **A, s_min 0.4**. B: the cluster box has 3D IoU >= tau_fix with the hit GT
for 8.4 to 13.3 % of B hits; class from size agrees with the GT class for 50.0 to 71.0 % of B hits
(minimum and maximum over the 24 configurations).

Source A on dev, coverage [%] (hits / missed objects) and false hints per frame:

| s_min | coverage | false / frame, mean (median) | Car | Pedestrian | Cyclist | 0-20 m | 20-40 m | 40+ m |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 18.2 (1443 / 7944) | 0.25 (0) | 16.9 | 22.2 | 12.5 | 23.9 | 18.2 | 14.0 |
| **0.4** | **33.4 (2654 / 7944)** | **0.80 (1)** | 30.3 | 40.8 | 26.8 | 39.5 | 36.5 | 25.9 |
| 0.3 | 46.1 (3665 / 7944) | 1.94 (2) | 42.2 | 54.2 | 41.4 | 49.7 | 51.6 | 38.1 |
| 0.2 | 56.7 (4508 / 7944) | 4.54 (4) | 53.3 | 62.2 | 58.0 | 55.7 | 63.0 | 51.2 |
| 0.1 | 64.6 (5128 / 7944) | 13.45 (12) | 62.0 | 67.1 | 69.9 | 60.0 | 69.5 | 62.9 |

## Test: A, s_min 0.4, once

| | dev (`b8b710`) | **test** |
|---|---|---|
| missed objects in the view | 7944 | 8557 |
| hints | 8281 | 10448 |
| coverage | 33.4 % | **40.3 %** (3449) |
| false hints per frame, mean (median) | 0.80 (1) | **1.10 (1)** |
| false hints not counted (in a DontCare box) | 2125 | 2976 |
| false per frame if DontCare hints counted | 1.29 | 1.92 |
| false within tolerance of a matched GT / within 2 m of an ignore class | 4 / 244 | 38 / 233 |
| class of the hint agrees with the GT (hits) | 95.0 % | 95.0 % |

The test misses the budget of 1 false hint per frame (1.10). The coverage is higher than on dev
(40.3 versus 33.4 %): the test has more missed Pedestrians (3721 versus 2650), and A covers them best.

Coverage by class and distance [%] (hits / missed objects):

| split | Car | Pedestrian | Cyclist | 0-20 m | 20-40 m | 40+ m |
|---|---|---|---|---|---|---|
| dev | 30.3 (1344 / 4439) | 40.8 (1081 / 2650) | 26.8 (229 / 855) | 39.5 (825 / 2091) | 36.5 (1073 / 2938) | 25.9 (756 / 2915) |
| test | 31.2 (1419 / 4553) | 52.2 (1941 / 3721) | 31.4 (89 / 283) | 54.5 (1707 / 3134) | 44.0 (1146 / 2606) | 21.2 (596 / 2817) |

## Coverage by the number of LiDAR points in the GT box [%] (hits / missed objects)

| run | 0 | 1-10 | 11-50 | > 50 |
|---|---|---|---|---|
| KITTI dev, A s0.4 | 5.0 (8 / 159) | 17.4 (226 / 1301) | 34.9 (1197 / 3428) | 40.0 (1223 / 3056) |
| KITTI test, A s0.4 | 3.0 (12 / 394) | 18.1 (292 / 1612) | 40.3 (935 / 2322) | 52.3 (2210 / 4229) |
| nuScenes, clean_666 | 0.0 (0 / 13) | 1.5 (27 / 1761) | 20.4 (125 / 614) | 31.1 (47 / 151) |
| nuScenes, SECOND | 0.0 (0 / 13) | 2.8 (49 / 1754) | 25.3 (130 / 513) | 25.7 (28 / 109) |
| nuScenes, e9_all_seed666 | 0.0 (0 / 13) | 17.5 (300 / 1713) | 44.3 (167 / 377) | 56.9 (33 / 58) |

A hint needs a detection; an object with no or very few points gets almost none.

## nuScenes mini, descriptive (A, s_min 0.4, unchanged; no DontCare)

| model | missed objects | coverage | false / keyframe, mean (median) | Car | Pedestrian | Cyclist* | 0-20 m | 20-40 m | 40+ m |
|---|---|---|---|---|---|---|---|---|---|
| clean_666 | 2539 | 7.8 (199) | 0.71 (1) | 12.9 (183 / 1418) | 1.5 (16 / 1084) | 0.0 (0 / 37) | 12.6 (73 / 580) | 9.5 (119 / 1247) | 1.0 (7 / 712) |
| SECOND | 2389 | 8.7 (207) | 0.59 (0) | 13.3 (169 / 1274) | 3.4 (37 / 1078) | 2.7 (1 / 37) | 12.4 (64 / 517) | 11.7 (136 / 1160) | 1.0 (7 / 712) |
| e9_all_seed666 | 2161 | 23.1 (500) | 1.58 (1) | 21.7 (250 / 1153) | 25.2 (245 / 974) | 14.7 (5 / 34) | 45.3 (172 / 380) | 26.4 (287 / 1089) | 5.9 (41 / 692) |

\* 34 to 37 missed Cyclists: not interpretable. The fine-tuned model is the system of its own row
(score 0.6, min_hits 3, max_age 5 on its own detections), so it misses fewer objects and its hints
come from its own low-score detections.

## Reading
* Detections below the threshold (A) are the only source that fits the budget on dev. Clusters (B) and
  A+B produce at least about 9 false hints per frame on every configuration; geometric clusters without
  a detector are too noisy for hints, and their boxes are rarely good enough to keep (9 to 13 %).
* On test the chosen A s0.4 covers 40.3 % of missed objects at 1.10 false hints per frame (median 1):
  slightly over the budget of 1, which dev chose. With DontCare hints counted as false it would be 1.92.
* Coverage falls with distance (test: 54.5 % at 0-20 m, 21.2 % at 40+ m) and with fewer points in the
  box; objects with no points are practically never hinted.
* On nuScenes the KITTI-trained detectors give almost no useful hints (8 to 9 %, near zero for
  Pedestrian and beyond 40 m). After fine-tuning (E9) A covers 23.1 % (45.3 % at 0-20 m) at
  1.58 false hints per keyframe; the parameters were not tuned on nuScenes.
* Nothing goes into the application; a hint feature would be its own ADR (ADR 0039).

## ADR 0043: recomputed 2026-12-28/29 (`experiments-v2.15`)

Scans and labels are now paired by the frame number from the file name; KITTI 0001 has no scans
177-180, so its labels were shifted by 4 frames from frame 177 on. Recomputed on CPU from the cache, code
`a73f8e9`, new run ids, the files above stay as they were. Only 0001 changes. Old -> new for every value:
`results/ADR0043/` (README, compare.json).

Dev `20261229-005252_e10_hints_dev_b8b710` (replaces `fabc4f` as the dev reference; reference E3 run `ecbfb4`):
the selection is unchanged (A, s_min 0.4 at budget 1; same Pareto fronts; B and A+B nothing within budget).
Missed objects 8835 -> 8156 (in view 8629 -> 7944), coverage of A s0.4 30.04 -> 33.41 %. The test run
`49065e` (frozen from `fabc4f`) has no 0001 and stays as it is. Since `experiments-v2.16` every dev number
in this README is from `b8b710` (code `941673e`, the same E10 code as `a73f8e9`); the values of `fabc4f`:
`results/ADR0043/` and git history.
