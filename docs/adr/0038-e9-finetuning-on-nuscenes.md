# 0038 E9: fine-tuning PointPillars clean_666 on nuScenes trainval part 01, evaluated on the 10 mini scenes

Status: accepted (protocol, user request of 2026-12-10; amended by the user the same day before any
training: exclusion by log, note on the fixed epochs, second seed; see the last section). Written and
committed before any training.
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
* The official nuScenes train / val split plays no role here.

## Decision: data
* **Conversion**: the 85 complete scenes with the converter of ADR 0035 (`run_convert_nuscenes`,
  now with `--version v1.0-trainval --variants aligned --experiment E9`; the mini defaults are
  unchanged, checked byte-identical on scene-0103), variant `aligned` only, to
  `data/processed/nuscenes_trainval/aligned/` in the worktree. Same frames (10 Hz), axes, sensor height
  shift, classes and ignore types as ADR 0035. scene-0061 is converted only to check that its trainval
  conversion equals its mini conversion; it is not used.
* **Training scenes: exclusion by log.** Scenes of one log (`scene.log_token`) can overlap in place
  and time, so every part-01 scene whose log is the log of any of the 10 mini scenes is excluded, not
  only the mini scenes themselves. Logs of the mini scenes: scene-0061 n015-2018-07-24-11-22-45+0800;
  scene-0103 n008-2018-08-01-15-16-36-0400; scene-0553 n008-2018-08-28-16-43-51-0400; scene-0655
  n008-2018-08-27-11-48-51-0400; scene-0757 n008-2018-08-30-15-16-55-0400; scene-0796
  n015-2018-10-02-10-50-40+0800; scene-0916 n015-2018-10-08-15-36-50+0800; scene-1077, scene-1094,
  scene-1100 n015-2018-11-21-19-38-26+0800 (8 logs). Part 01 (11 logs) contains two of them, the logs
  of scene-0061 and scene-0103: **18 scenes excluded** (scene-0055 to scene-0061, scene-0092 to
  scene-0102; 713 keyframes; list in the config). **Training scenes: 67** (2663 keyframes; GT in the
  front wedge: Car 4499, Pedestrian 5736, Cyclist 111; ignore types Truck 2885, Misc 3090).
  **Evaluation scenes**: the 10 mini scenes, converted data of E6. No evaluation scene and no scene of
  an evaluation log contributes a frame, a GT box or a GT database entry to any training.
* **Training samples**: keyframes only (annotations exist only there), points of the `aligned`
  variant cropped to the front wedge (|azimuth| <= 39.75 deg, as the detector input of E6 / E7);
  GT boxes with center in the wedge. Classes as ADR 0035: Car, Pedestrian, Cyclist are trained;
  the ignore types (Misc, Truck, Van) and evaluated boxes without a LiDAR point are written with
  their KITTI type and dropped by OpenPCDet's class filter, as Van / Truck / Misc in KITTI training.
* **GT database for gt_sampling**: built per training set from its own scenes only (the 5-scene
  model samples only from the 5 scenes).
  A class whose pool is empty after OpenPCDet's point filter (>= 5 points) is left out of that set's
  `SAMPLE_GROUPS` (OpenPCDet's sampler stops on an empty pool; a small pool only gives fewer samples).
  From the training data alone: Cyclist has 0 such entries in the 5- and the 20-scene set (0 and 7
  boxes in total), 13 in the full set; so s5 and s20 sample Car:15, Pedestrian:15, the full set also
  Cyclist:15 (pool sizes Car / Pedestrian: s5 205 / 226, s20 664 / 741, all 2697 / 1990).
* The KITTI object layout and the OpenPCDet infos for these samples are written by experiment code
  (`experiments/run_e9_prepare.py`)
  (nothing in `OpenPCDet/` changes); the camera FOV filter of OpenPCDet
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
* **Learning curve**: fine-tuning on 5, 20 and all 67 training scenes. Subsets drawn once,
  `numpy.random.default_rng(38).permutation(sorted(train_scenes))`, first 5 and first 20, so the
  smaller sets are contained in the larger ones; the lists are in the config. The first draw (from
  84 scenes, before the exclusion by log) contained excluded scenes (scene-0094 in the 5; scene-0055,
  -0057, -0094, -0095 in the 20), so both subsets were **redrawn with the same seed from the 67
  remaining scenes**: 5 scenes, 199 keyframes (Car 273, Pedestrian 598, Cyclist 0); 20 scenes, 796
  keyframes (Car 970, Pedestrian 2142, Cyclist 7); all 67, 2663 keyframes.
* **Fixed number of epochs**: the same 20 epochs for every set, so the smaller sets get fewer
  optimisation steps (about 1000, 4000 and 13300 steps of batch 4). Their results are therefore
  rather an underestimate of what that amount of data can give (a conservative direction): a smaller
  set is not given a longer schedule to compensate.
* **Second seed**: the full set is trained a second time with seed 1, same protocol (runs
  `s5_seed666`, `s20_seed666`, `all_seed666`, `all_seed1` of the config). The two full-set models give
  an idea of the training spread; neither is chosen over the other.
* One model per process (`docs/known_issues.md`), one GPU job at a time.

## Decision: evaluation (unchanged from E6 / E7)
On the 10 mini scenes, variant `aligned`, front wedge +-39.75 deg, keyframes:
* detection: AP40 3D and BEV per class and for Car by distance (0 to 20, 20 to 40, over 40 m), repo
  metric as E6;
* tracking and effort: tracker on all 10 Hz frames, CLEAR MOT and effort v2.1 on keyframes as E7,
  MOTA, IDS and v2.1 ratio for all classes, Car and Car by distance, configurations a (0.6 / 3 / 5) and
  c (0.5 / 3 / 3); effort on 2 Hz keyframes, not comparable with KITTI (ADR 0035).
* Reference: clean_666 without fine-tuning on the same scenes, run through the same E9 evaluation
  (detection into the E9 cache, same scripts and code version); its numbers are checked against the
  E6 / E7 result files.
* **Cyclist**: reported, but not reliable at these sizes: 0 / 7 / 111 Cyclist boxes in the training
  sets and 37 in the evaluation view (E6); the result files and the README say so.
* Mini chooses nothing: there is no selection among the three fine-tuned models; all three and the
  reference are reported. A fine-tuned model is not proposed as a new default by E9.

## Consequences
* Converted trainval data (about 9 GB for the aligned variant) and the training outputs stay out of git.
* The result files of E9 record the scene lists, the subset seed and the start weights; the
  conversion record lists per scene frames, keyframes and GT counts.
* The mini scenes stay the only evaluation data for nuScenes; any later use of them for a choice would
  need its own ADR.

## Amendment of 2026-12-10 (user, before any training)
1. Exclusion from training by log instead of by scene (above): 18 instead of 1 scene excluded,
   67 training scenes; the subsets of 5 and 20 were redrawn with the same seed.
2. The fixed number of epochs stays; smaller sets get fewer steps, so their results are rather an
   underestimate (above).
3. A second seed (1) for the full set, same protocol.
Cyclist results are reported and marked unreliable.

## Implementation (fixed before training)
* `experiments/run_e9_prepare.py`: from the converted `aligned` data, per training set a KITTI object
  layout in `data/processed/e9_kitti/`: keyframe points cropped to the front wedge, calib in the
  object format (the virtual camera of ADR 0035), infos `kitti_infos_<set>.pkl` with the annotations
  of the boxes with center in the wedge (difficulty 0, 2D box empty), GT database
  `gt_database_<set>/` with `kitti_dbinfos_<set>.pkl` from that set's samples only (OpenPCDet's own
  `points_in_boxes_cpu`, same record format as `create_groundtruth_database`; every trained class has a
  key, empty if the set has none of it, because OpenPCDet's sampler reads every class).
* `experiments/run_train_detector.py` gets an optional `pretrained_model` (passed to OpenPCDet's
  `train.py --pretrained_model`, which loads the weights before training); without it nothing changes.
  Derived config: clean_666's `pointpillar_train_clean.yaml` with DATA_PATH, DATA_SPLIT, INFO_PATH,
  DB_INFO_PATH of the set, `FOV_POINTS_ONLY: false`, `USE_ROAD_PLANE: false`, LR 0.0003, 20 epochs.
  OpenPCDet's test split during training: a stub of 8 keyframes of the training set (its end-of-training
  evaluation is not used).
* Evaluation: `run_e6_nuscenes_detection` (`E9_nuscenes_detection.yaml`, experiment E9, variant
  aligned, front view only, one model per process) and `run_e7_nuscenes_tracking`
  (`E9_nuscenes_tracking.yaml`, cache of E9); inference uses clean_666's config with the fine-tuned
  weights (same model, same input processing).
