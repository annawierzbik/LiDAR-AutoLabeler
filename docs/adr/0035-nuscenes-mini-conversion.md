# 0035 nuScenes v1.0-mini for E6 and E7: conversion to the KITTI tracking layout, 10 Hz frames

Status: accepted (conversion and evaluation, user decisions of 2026-12-06 and 2026-12-07)

## Context
E6 (cross-dataset detection) and E7 (tracking and effort, no training) run the KITTI pipeline on
nuScenes v1.0-mini (10 scenes, ~20 s each, LIDAR_TOP sweeps at ~20 Hz, annotated keyframes at 2 Hz).
The pipeline reads the KITTI tracking layout (`ingestion/sequence.py`: velodyne/<seq>/*.bin with
x, y, z, intensity; calib/<seq>.txt; label_02/<seq>.txt in camera coordinates). Decisions of the user
(2026-12-06): no training and no tuning on mini; KITTI-trained clean_666, clean_1 and the zoo
detectors (no overlap with nuScenes); tracker at 10 Hz, evaluation and effort only at the keyframes;
main result in the front field of view with the existing azimuth FOV mode, 360 degrees secondary;
a raw and an aligned variant of the points.

## Decision: converter (`experiments/lib/nuscenes_convert.py`, `experiments/run_convert_nuscenes.py`)
* **Output** in the KITTI tracking layout under `data/processed/nuscenes_mini/<variant>/training/`,
  one sequence per scene (folder = scene name), so detection, caching, tracking and evaluation code
  read it unchanged with another data root. `<variant>/frames/<scene>.json` lists per frame the
  sweep token, timestamp and whether it is a keyframe.
* **Frames**: every other LIDAR_TOP sweep (~10 Hz), on the parity that contains every keyframe; one
  sweep per frame (no accumulation). If the keyframes of a scene do not share one parity, the stride-2
  grid restarts at each keyframe and the conversion record counts the steps that are not 2 sweeps.
* **Axes**: points are rotated by the LiDAR's calibrated rotation into ego axes (x forward, y left,
  z up, as the KITTI Velodyne); the origin stays at the sensor. This is a change of axes, applied to
  both variants. The ring column is dropped.
* **Variants**: `raw` keeps intensity 0..255 and the nuScenes sensor height; `aligned` divides
  intensity by 255 (KITTI 0..1) and adds (sensor height - 1.73 m) to z, which puts the ground where
  it is for the KITTI Velodyne (1.73 m, as `verification.controller.GROUND_Z`). GT boxes get the same
  shift. Sensor height = z of the LiDAR's calibrated translation (ego origin on the ground).
* **GT**: keyframe annotations only, written as label_02 lines through a virtual camera at the sensor
  origin (calib: `Tr_velo_cam` = axis permutation, `R_rect` = I), so `label_to_box` returns the box in
  the converted frame exactly. P2 holds the CAM_FRONT intrinsics only because the format needs a
  projection; the camera FOV mode and `Calibration.in_image_fov` are **not** valid on these sequences.
  Track id = instance, numbered per scene. Boxes keep yaw only (as KITTI boxes): in the LiDAR frame
  the nuScenes boxes are tilted by the road slope relative to the car (median 1.6 deg, max 4.6 deg
  over the 18538 annotations of mini); the dropped tilt moves a corner by at most
  sin(tilt) x half the box diagonal.
* **Classes**: car -> Car; adult, child, construction worker, police officer -> Pedestrian; bicycle
  with attribute `cycle.with_rider` -> Cyclist. Ignore regions (a detection on them is not a false
  positive): bicycle without rider, motorcycle, personal mobility, wheelchair, stroller (Misc); truck,
  buses, trailer, construction vehicle (Truck); ambulance, police vehicles (Van); and every evaluated
  box with no LiDAR point (Misc), as nuScenes' own tracking evaluation drops such boxes. Animals,
  movable and static objects are not written.

## Decision: evaluation on keyframes, field of view for GT and predictions
* The tracker runs on every 10 Hz frame; CLEAR MOT, detection AP and the effort models see only the
  keyframes (the evaluator gets the keyframe subsequence).
* Time units: tracker `max_age` and `min_hits` count 10 Hz frames, as on KITTI (max_age 5 = 0.5 s,
  min_hits 3 = 0.3 s). **The annotation unit of the effort model is the 2 Hz keyframe sequence**:
  `MAX_GAP` = 3 counts keyframes, i.e. 1.5 s here against 0.3 s on KITTI (3 frames at 10 Hz), and
  the tool's initial gap filling of the predictions also runs on the keyframes. Effort numbers on
  nuScenes are therefore **not directly comparable with KITTI**; the E7 result files say so.
* Main view: GT and predictions whose box center lies in the azimuth wedge of the detector crop
  (|azimuth| <= 39.75 deg, `detection.fov.AZIMUTH_THETA_DEG`); detector crop `azimuth`.
  Secondary view: 360 degrees, no filter, detector crop `none`. The KITTI models' point cloud range
  covers x >= 0 only (|y| <= 39.68 or 40 m), so in the 360 degree view the rear half is never
  detected; it shows how much of the scene a KITTI model can cover at all.
* Detection AP: `experiments.lib.repo_eval.evaluate` (the repo's DetectionEvaluator, AP40, 3D and BEV
  IoU) on frames whose GT and predictions are already restricted to the view, with its camera filter
  off; per distance with `experiments.lib.distance_bins` for every class.

## Consequences
* nuscenes-devkit 1.2.0 is an experiments-only requirement, with opencv-python pinned below 5 so that
  pip check passes with numpy 1.26.4.
* The converted data (~1 GB per variant) stays out of git under `data/processed/`.
