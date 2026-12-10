# E9: fine-tuning PointPillars clean_666 on nuScenes trainval part 01, evaluated on the 10 mini scenes

ADR 0038 (protocol committed and pushed before any training: `debc49c`, amended `c2f4f2d`). Training
scenes: the 67 complete part-01 scenes whose log is not the log of a mini scene (18 scenes of two mini
logs excluded); learning curve 5 / 20 / 67 scenes (subsets drawn once with seed 38, nested); 20 epochs,
batch 4, adam_onecycle max LR 0.0003, start weights clean_666 (127 / 127 tensors loaded in every run),
**last epoch only**, nothing chosen on mini. Evaluation unchanged from E6 / E7: 10 mini scenes, variant
aligned, front wedge +-39.75 deg, AP40 on keyframes, tracker on all 10 Hz frames, CLEAR MOT and effort
v2.1 on keyframes.

Code: `c2f4f2d` (data preparation, s5 training), `fe24a49` (the other trainings and all evaluation;
differs from `c2f4f2d` only by the added E10 files); not dirty.

## Runs

| run | training set | keyframes | steps (batch 4) | training time | result files |
|---|---|---|---|---|---|
| s5_seed666 | 5 scenes | 199 | 1000 | 13 min | `20261210-211844_train_seed666_1abca2`, det. `..._232312_..._543c25` |
| s20_seed666 | 20 scenes | 796 | 3980 | 22 min | `20261210-213159_train_seed666_7ecf6a`, det. `..._232349_..._ee5546` |
| all_seed666 | 67 scenes | 2663 | 13320 | 45 min | `20261210-215357_train_seed666_6bae8d`, det. `..._232427_..._99fabe` |
| all_seed1 | 67 scenes, seed 1 | 2663 | 13320 | 43 min | `20261210-223859_train_seed1_1f222b`, det. `..._232504_..._ee8726` |
| clean_666 (reference) | none | | | | det. `20261210-232228_e6_nuscenes_detection_78db95` |

Tracking of all five models: `20261210-232542_e7_nuscenes_tracking_06a062`. Data preparation:
`20261210-211753_prepare_a886ef`; conversion: `20261210-210113_nuscenes_conversion_2ffdab`.
Training return code 1 in all runs is OpenPCDet's end-of-training evaluation (numba, known); the 20th
checkpoint exists in every run and is the exported one.

**Reference check**: clean_666 through the E9 evaluation is identical to the E6 result
(`20261207-215220_e6_nuscenes_detection_f7b34c`, aligned / front, exact JSON) and to the E7 headlines
(`20261208-230846_e7_nuscenes_tracking_3d1580`, all subsets, configurations a and c).

## Detection, AP40 [%] (1665 Car, 1084 Pedestrian, 37 Cyclist GT boxes in the view)

BEV:

| model | Car | Car 0-20 m | Car 20-40 m | Car 40+ m | Pedestrian | Cyclist* |
|---|---|---|---|---|---|---|
| clean_666 (no fine-tuning) | 15.0 | 55.5 | 5.2 | 0.1 | 2.2 | 0.1 |
| e9 s5 | 28.0 | 63.0 | 25.1 | 2.5 | 23.7 | 0.0 |
| e9 s20 | 39.7 | 82.6 | 36.7 | 4.9 | 28.1 | 0.0 |
| e9 all, seed 666 | 43.3 | 85.3 | 41.4 | 5.8 | 25.2 | 2.4 |
| e9 all, seed 1 | 43.0 | 85.2 | 41.7 | 5.8 | 25.4 | 3.1 |

3D:

| model | Car | Car 0-20 m | Car 20-40 m | Car 40+ m | Pedestrian | Cyclist* |
|---|---|---|---|---|---|---|
| clean_666 (no fine-tuning) | 3.9 | 21.9 | 0.0 | 0.0 | 1.1 | 0.0 |
| e9 s5 | 9.2 | 29.0 | 6.6 | 0.0 | 15.0 | 0.0 |
| e9 s20 | 18.6 | 51.0 | 14.9 | 0.1 | 17.7 | 0.0 |
| e9 all, seed 666 | 20.7 | 56.9 | 14.5 | 0.4 | 16.0 | 1.7 |
| e9 all, seed 1 | 20.9 | 57.7 | 14.1 | 0.3 | 15.6 | 2.1 |

\* **Cyclist is not reliable**: 0 / 7 / 111 Cyclist boxes in the training sets (s5 and s20 sample no
Cyclist in gt_sampling, ADR 0038) and 37 in the evaluation view.

## Tracking: MOTA [%] / IDS / effort v2.1 ratio

Effort on 2 Hz keyframes, not comparable with KITTI (ADR 0035); ratio < 1 means less work than manual
annotation.

Configuration (a), score 0.6, min_hits 3, max_age 5:

| model | all classes | Car | Car 0-20 m | Car 20-40 m | Car 40+ m |
|---|---|---|---|---|---|
| clean_666 | 6.9 / 9 / 1.013 | 11.6 / 9 / 1.022 | 41.5 / 2 / 0.966 | 5.4 / 5 / 1.044 | -0.6 / 0 / 1.008 |
| e9 s5 | 10.6 / 15 / 0.986 | 13.0 / 11 / 0.987 | 44.4 / 2 / 0.856 | 6.1 / 6 / 1.003 | 0.4 / 0 / 1.003 |
| e9 s20 | 18.4 / 10 / 0.965 | 23.7 / 8 / 0.958 | 66.1 / 0 / 0.697 | 16.1 / 4 / 0.977 | 3.0 / 1 / 1.018 |
| e9 all, seed 666 | 20.1 / 14 / 0.945 | 27.3 / 9 / 0.923 | 73.2 / 0 / 0.557 | 20.5 / 2 / 0.967 | 3.9 / 1 / 1.010 |
| e9 all, seed 1 | 19.9 / 14 / 0.943 | 27.6 / 6 / 0.912 | 72.9 / 0 / 0.527 | 21.7 / 1 / 0.956 | 2.6 / 1 / 1.020 |

Configuration (c), score 0.5, min_hits 3, max_age 3:

| model | all classes | Car | Car 0-20 m | Car 20-40 m | Car 40+ m |
|---|---|---|---|---|---|
| clean_666 | 5.4 / 17 / 1.026 | 9.1 / 17 / 1.043 | 30.6 / 3 / 0.985 | 6.2 / 9 / 1.079 | -1.9 / 0 / 1.020 |
| e9 s5 | 14.1 / 35 / 1.002 | 16.2 / 22 / 1.012 | 51.2 / 3 / 0.856 | 9.5 / 13 / 1.030 | 1.1 / 0 / 1.020 |
| e9 s20 | 19.9 / 34 / 0.986 | 23.7 / 18 / 0.988 | 68.6 / 3 / 0.708 | 15.1 / 9 / 1.024 | 3.2 / 2 / 1.038 |
| e9 all, seed 666 | 22.3 / 29 / 0.966 | 29.2 / 15 / 0.948 | 74.8 / 0 / 0.568 | 24.6 / 6 / 0.993 | 2.4 / 3 / 1.041 |
| e9 all, seed 1 | 22.6 / 26 / 0.960 | 29.4 / 14 / 0.941 | 74.3 / 0 / 0.545 | 25.0 / 5 / 0.995 | 2.8 / 2 / 1.038 |

## Reading
* Fine-tuning helps a lot for detection: Car BEV AP40 15.0 -> 43.3 % (67 scenes), most of it already
  with 20 scenes (39.7 %); Car 3D 3.9 -> 20.7 %; Pedestrian BEV 2.2 -> 25 %. The smaller sets get fewer
  steps (fixed epochs), so their numbers are rather an underestimate (ADR 0038).
* The two seeds of the full set agree closely (Car BEV 43.3 / 43.0, MOTA (a) 20.1 / 19.9, v2.1 (a)
  0.945 / 0.943); the spread from the seed is small next to the learning-curve differences.
* Effort: only near the sensor does the system save clear work. Car 0-20 m, configuration (a): v2.1
  0.966 -> 0.557 (full set). Overall v2.1 goes from 1.013 to 0.945; beyond 20 m it stays about 1
  (no gain), beyond 40 m detection stays near zero (BEV AP40 under 6 %).
* Cyclist: see above, not interpretable.
* Nothing is chosen on mini; no fine-tuned model is proposed as a default (ADR 0038).
