# 0038 E9: fine-tuning PointPillars clean_666 on nuScenes trainval part 01, evaluated on the 10 mini scenes

Status: accepted (protocol, user request of 2026-12-10); written and committed before any training.
Config: `experiments/configs/E9_finetune.yaml` (scene lists, subsets, hyperparameters).

## Context
E6 and E7 (ADR 0035) ran KITTI-trained detectors on nuScenes v1.0-mini without training: clean_666
reaches Car BEV AP40 15.0 % in the front wedge (0 to 20 m: 55.5 %, beyond 40 m: 0.1 %), and the
effort ratio v2.1 is about 1 (no gain over manual annotation). E9 measures how much fine-tuning on
nuScenes data that mini never saw changes this, and how it depends on the amount of training data.

Data (`data/raw/nuscenes_trainval`, junction `data/raw/nuscenes_trainval` in the experiments
worktree): the v1.0-trainval tables (all 850 scenes) and the LIDAR_TOP files of part 01 (sweeps and
keyframes, no cameras). Data check of 2026-12-10, every LIDAR_TOP `sample_data` record of every scene
against the files (present, size a positive multiple of 20 bytes = 5 float32 per point):

* 85 scenes complete (3376 keyframes, 29323 sweeps), 765 scenes without any file, none partial.
* The 10 mini scenes are all in the trainval tables; **only scene-0061 is among the 85** (39 keyframes).
  The other nine mini scenes have no LiDAR file in part 01.
* Of the 84 remaining scenes, 61 are in the official nuScenes train split and 23 in val; the official
  split plays no role here.

## Decision: data
* **Conversion**: the 85 complete scenes with the converter of ADR 0035 (`run_convert_nuscenes`,
  now with `--version v1.0-trainval --variants aligned --experiment E9`; the mini defaults are
  unchanged, checked byte-identical on scene-0103), variant `aligned` only, to
  `data/processed/nuscenes_trainval/aligned/` in the worktree. Same frames (10 Hz), axes, sensor height
  shift, classes and ignore types as ADR 0035. scene-0061 is converted only to check that its trainval
  conversion equals its mini conversion; it is not used.
* **Training scenes**: the 84 complete scenes without scene-0061 (3337 keyframes). **Evaluation
  scenes**: the 10 mini scenes, converted data of E6. No evaluation scene contributes a frame, a GT
  box or a GT database entry to any training.
* **Training samples**: keyframes only (annotations exist only there), points of the `aligned`
  variant cropped to the front wedge (|azimuth| <= 39.75 deg, as the detector input of E6 / E7);
  GT boxes with center in the wedge. Classes as ADR 0035: Car, Pedestrian, Cyclist are trained;
  the ignore types (Misc, Truck, Van) and evaluated boxes without a LiDAR point are written with
  their KITTI type and dropped by OpenPCDet's class filter, as Van / Truck / Misc in KITTI training.
* **GT database for gt_sampling**: built per training set from its own scenes only (the 5-scene
  model samples only from the 5 scenes).
* The KITTI object layout and the OpenPCDet infos for these samples are written by experiment code
  (nothing in `OpenPCDet/` changes; ADR 0028 settings recorded); the camera FOV filter of OpenPCDet
  is off (`FOV_POINTS_ONLY: false`; the virtual camera of ADR 0035 is not a real FOV) because the
  points are already cropped; no road planes (`USE_ROAD_PLANE: false`); difficulty is not defined
  without a camera, every box gets difficulty 0 (`filter_by_difficulty: [-1]` keeps them).

## Decision: training (fixed now; no search, no choice on mini)
* Start: clean_666 (`pointpillar_train_clean_seed666.pth`, its config), all weights loaded.
* Hyperparameters, identical for every training set: 20 epochs, batch size 4, `adam_onecycle` with
  max LR **0.0003** (1/10 of the 0.003 used to train clean_666 from scratch), the other optimizer
  values of clean_666 (weight decay 0.01, moms 0.95 / 0.85, pct_start 0.4, div_factor 10, gradient
  clip 10), the augmentations of clean_666 (gt_sampling with the groups and point filters of the
  config, flip along x, rotation +-45 deg, scaling 0.95 to 1.05), seed 666.
* **Only the checkpoint of the last epoch** is exported and evaluated. No intermediate checkpoint is
  evaluated on mini. OpenPCDet's end-of-training evaluation is pointed at training-scene infos and its
  output is not used.
* **Learning curve**: fine-tuning on 5, 20 and all 84 training scenes. Subsets drawn once,
  `numpy.random.default_rng(38).permutation(sorted(train_scenes))`, first 5 and first 20, so the
  smaller sets are contained in the larger ones (5 scenes: 200 keyframes; 20 scenes: 795; all:
  3337); the lists are in the config. With a fixed number of epochs the smaller sets get fewer
  iterations (about 1000, 4000 and 16700 steps of batch 4).
* One model per process (`docs/known_issues.md`), one GPU job at a time.

## Decision: evaluation (unchanged from E6 / E7)
On the 10 mini scenes, variant `aligned`, front wedge +-39.75 deg, keyframes:
* detection: AP40 3D and BEV per class and for Car by distance (0 to 20, 20 to 40, over 40 m), repo
  metric as E6;
* tracking and effort: tracker on all 10 Hz frames, CLEAR MOT and effort v2.1 on keyframes as E7,
  MOTA, IDS and v2.1 ratio for all classes, Car and Car by distance, configurations a (0.6 / 3 / 5) and
  c (0.5 / 3 / 3); effort on 2 Hz keyframes, not comparable with KITTI (ADR 0035).
* Reference: clean_666 without fine-tuning on the same scenes (the E6 / E7 numbers, recomputed by the
  E9 evaluation from the E6 cache with the same code).
* Mini chooses nothing: there is no selection among the three fine-tuned models; all three and the
  reference are reported. A fine-tuned model is not proposed as a new default by E9.

## Consequences
* Converted trainval data (about 9 GB for the aligned variant) and the training outputs stay out of git.
* The result files of E9 record the scene lists, the subset seed and the start weights; the
  conversion record lists per scene frames, keyframes and GT counts.
* The mini scenes stay the only evaluation data for nuScenes; any later use of them for a choice would
  need its own ADR.
