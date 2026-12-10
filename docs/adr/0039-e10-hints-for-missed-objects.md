# 0039 E10: hints for objects the system missed (analysis only)

Status: accepted (protocol, user request of 2026-12-10). Written and committed before any run.
Config: `experiments/configs/E10_hints.yaml`; code: `experiments/run_e10_hints.py`,
`experiments/lib/hints.py`. No UI, no change to the application, nothing is exported.

## Question
What fraction of the objects the system misses can be pointed out to the annotator by a hint, and at
what cost in false hints?

## Data and split
KITTI tracking, split v2 (`splits/kitti_tracking_dev_test_v2.json`). **Dev** (11 sequences, 4354
frames) chooses everything. **Test** (10 sequences) is run once, later, by the user, with a separate
frozen plan (`experiments/configs/E10_frozen_test.yaml`, written from the dev selection result,
`--final --frozen-from <dev run id>`, the split guard of `experiments/lib/splits.py`). Everything is
restricted to the camera field of view (KITTI has no GT outside it): `Calibration.in_image_fov` of
the box center or hint point, the same test as the detector crop.

## Definitions
* **System**: clean_666, configuration (a) of the frozen plan (score 0.6, min_hits 3, max_age 5, ADR
  0037), detections from the E1 cache (score >= 0.1, all 21 sequences cached, so no GPU is needed;
  the E9 training is not disturbed). System output of a frame = the confirmed tracks in the camera FOV,
  as CLEAR MOT sees them.
* **Missed object**: a GT object (Car, Pedestrian, Cyclist) left unmatched in a frame by CLEAR MOT
  (`TrackingEvaluator`, match IoU 0.3, unchanged). It is read from the evaluator after each update: a
  GT id is matched in frame t iff its last matched frame is t. Check: the number of missed objects
  equals the FN of the E3 dev run of configuration (a)
  (`20261206-130834_e3_grid_thr0.6_mh3_ma5_a780e2`); the result file records the comparison. DontCare
  labels are not GT (as in CLEAR MOT).
* **Hint**: a point with a suggested class; not a box; never exported.
* **Hit**: BEV center distance <= the tolerance of the missed object's class
  (`tracking.tracker.DEFAULT_MAX_CENTER_DISTANCE`: Car 2.0, Pedestrian 1.0, Cyclist 1.5 m). One hint hits
  at most one object and one object is hit by at most one hint: pairs within tolerance matched greedily
  by increasing distance. The suggested class does not have to agree (the annotator chooses the class);
  the class agreement of the hits is reported.
* **False hint**: a hint that hits no missed object. A false hint whose point projects into a DontCare
  box of the frame is not counted (there is no GT there; the count is reported). Reported descriptively:
  false hints within tolerance of a GT object the system did match, and within 2 m of an ignore-class
  object (Van, Truck, Tram, Person_sitting, Misc).

## Sources
* **A, detections below the threshold**: detections with score in [s_min, 0.6) whose BEV IoU with
  every box of the system output is <= 0.1; hint = the detection center, class = its label.
  Grid s_min in {0.1, 0.2, 0.3, 0.4, 0.5}. (Detections >= 0.6 that the tracker did not confirm are not
  part of A, as specified.)
* **B, geometric clusters**, per frame, points in the camera FOV within 80 m (horizontal):
  * ground: RANSAC plane (fixed: candidates z < -1.0 m within 40 m, 200 iterations with seed = frame
    index, inliers within 0.15 m, normal within 15 deg of vertical; fallback plane z = -1.73 m, frames
    counted); points 0.3 to 3.0 m above the plane are kept. RANSAC rather than a fixed height because
    KITTI roads slope and the sensor pitches; one plane per frame.
  * DBSCAN in 3D with a radius growing with distance: a pair is neighbours if its distance is
    <= eps(max(r_i, r_j)), eps(r) = max(eps_min, eps_per_m * r), r horizontal; core point with
    >= min_samples neighbours (itself included).
  * box of a cluster: minimum-area rectangle in BEV, from the ground under its center to the top
    point; hint = its center.
  * class from size (l >= w, h = top above ground; fixed): height outside 0.5 to 2.6 m rejected;
    Pedestrian l <= 1.2, w <= 1.2, h >= 1.0; Cyclist l <= 2.2, w <= 1.0, h >= 1.0; Car l <= 6.0, w <= 2.5,
    0.8 <= h <= 2.2; anything else rejected.
  * a cluster with >= half of its points inside a system box (BEV) is dropped.
  * temporal variant: a cluster is kept if a size-valid cluster lies within 2 m (BEV) in frame t-1 or
    t+1, i.e. present in >= 2 of the 3 frames (a missing neighbour at a sequence end counts as absent).
    No ego-motion compensation: the KITTI tracking oxts are not in the data (`data/raw/training` has
    calib, label_02, velodyne only); 2 m covers about 70 km/h of relative motion at 10 Hz.
  * grid: eps_min {0.3, 0.5} m x eps_per_m {0.01, 0.02} x min_samples {5, 10, 20} x temporal
    {off, on} = 24 configurations.
* **A+B**: every A configuration with every B configuration (120); a B hint within the tolerance of the
  larger of the two classes from an A hint is a duplicate and dropped (A is kept).

## Metrics (per configuration, pooled over the frames)
* coverage of missed objects: overall; per class; per distance (0 to 20, 20 to 40, over 40 m,
  horizontal distance of the GT center from the LiDAR); per number of LiDAR points in the GT box
  (0, 1 to 10, 11 to 50, over 50; full point cloud of the frame);
* false hints per frame, mean and median over all frames (frames without hints included);
* coverage-versus-noise curve per source (every configuration; Pareto front marked);
* for B (and the B hints of A+B): fraction of hit objects whose cluster box has 3D IoU with the GT
  >= tau_fix of the class (Car 0.7, Pedestrian 0.5, Cyclist 0.5; `iou_3d` as effort v2.1).

## Selection rule (dev)
Per source: the configuration with the largest coverage among those with on average <= 1 false hint
per frame; ties: fewer false hints per frame, then the more conservative configuration (higher s_min,
temporal on, more min_samples, smaller eps_min, smaller eps_per_m). The best source: the largest
coverage at budget 1 (ties: fewer false hints). Budgets 0.5 and 2 are reported descriptively. A source
with no configuration within the budget has no choice at that budget.

## After dev
Stop with a report. The frozen test plan holds the best source and its configuration and the run id of
the dev selection; the test runs that configuration only, once (by the user).

## nuScenes (descriptive)
The configurations chosen on dev, unchanged, on v1.0-mini, variant aligned, front wedge +-39.75 deg
(in place of the camera FOV), for clean_666 and SECOND (E6 cache) and, after E9, the fine-tuned
e9_all_seed666 (E9 cache). Missed objects on the keyframes, tracker on all 10 Hz frames as E7; temporal
neighbours are the neighbouring 10 Hz frames; no DontCare. Ground parameters unchanged (the aligned
variant puts the sensor at the KITTI height). Nothing is chosen on nuScenes.

## Consequences
* Result files in `results/E10/` (dev grid with selection, later test and nuScenes); no per-frame
  dumps in git.
* A source that reaches a useful coverage at budget 1 is a candidate for a later UI feature; that
  would be its own ADR.
