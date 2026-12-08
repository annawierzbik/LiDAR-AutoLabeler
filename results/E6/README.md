# E6: KITTI-trained detectors on nuScenes v1.0-mini (no training, no tuning)

ADR 0035. Code `098f573` (not dirty), `python -m experiments.run_e6_nuscenes_detection --config
experiments/configs/E6_nuscenes_detection.yaml --set run_models=[<model>]`, one model per process.
All 10 mini scenes, AP on the 404 keyframes; detections of all 1993 converted 10 Hz frames are cached
in `results/E6/cache/` (not committed) for E7. AP40 below in percent (the files store fractions), repo
metric (DetectionEvaluator; 3D IoU 0.7 Car, 0.5 Pedestrian / Cyclist; BEV with the same thresholds).

## Conversion (`20261207-213230_nuscenes_conversion_58bbfa.json`)
10 scenes, 3935 LIDAR_TOP sweeps -> 1993 frames (~10 Hz, single sweep), 404 keyframes, sensor height
1.840 m in every scene. In 9 of 10 scenes the keyframes do not share one sweep parity; there the
stride-2 grid restarts at keyframes (1 to 9 steps of 1 or 3 sweeps per scene, listed per scene).

## Main view: front wedge (|azimuth| <= 39.75 deg), `aligned` points

| model | Car 3D | Car BEV | Ped 3D | Ped BEV | Cyc 3D | Cyc BEV |
|---|---|---|---|---|---|---|
| clean_666 | 3.90 | 15.04 | 1.06 | 2.25 | 0.01 | 0.06 |
| clean_1 | 3.99 | 16.30 | 0.97 | 3.57 | 0.01 | 0.13 |
| zoo (PointPillars) | 3.27 | 17.97 | 1.09 | 2.22 | 0.00 | 0.04 |
| SECOND | 7.29 | 22.98 | 1.34 | 3.00 | 0.25 | 0.67 |
| PV-RCNN | 7.95 | 23.21 | 0.00 | 0.76 | 0.17 | 0.17 |
| Voxel R-CNN (Car) | 6.21 | 20.28 | -- | -- | -- | -- |

GT in this view: Car 1665, Pedestrian 1084, Cyclist 37 (too few for a Cyclist AP).
Car BEV AP40 by distance (GT 369 / 833 / 463): 0-20 m 55.5-72.0, 20-40 m 5.2-13.9, 40+ m 0.0-0.4.

**`raw` points (axes only): AP40 0.00 for every model and class** (SECOND Car BEV 0.05). With
intensity 0..255 (KITTI 0..1) the models fire on everything else: clean_666 on scene-0916 gives
48.6 boxes per frame, mostly Pedestrian / Cyclist, and 202 Car boxes against 2343 with `aligned`.

## Secondary view: 360 degrees, `aligned`
Car 3D / BEV: clean_666 1.81 / 7.37, clean_1 2.00 / 7.91, zoo 1.66 / 8.42, SECOND 4.45 / 11.62,
PV-RCNN 5.00 / 12.61, Voxel R-CNN 3.52 / 10.69 (GT 5516). The KITTI models' point cloud range covers
x >= 0 only, so the rear half is never detected; this view mainly shows that limit. `raw`: all 0.00.

## Notes
* **One model per process.** `detection.detector` merges each model's YAML into OpenPCDet's global
  `cfg`. In a first attempt with all models in one process (`..._80ea34.start.json`, no result file)
  Voxel R-CNN was built with PV-RCNN's PFE (checkpoint loaded 257/457) and failed. The caches of the
  models that had run after another model in that process (clean_1, zoo, SECOND, PV-RCNN) were deleted
  and recomputed; all results above come from separate processes (Voxel R-CNN 257/257). The rounded
  numbers of the first attempt were the same.
* Front view: GT of the evaluated classes and predictions with box center outside the wedge are
  dropped, ignore regions kept; distance = horizontal distance of the box center from the LiDAR.
* No tuning, no training; mini_train / mini_val play no role (KITTI-trained models).
