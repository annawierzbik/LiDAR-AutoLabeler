# 0030 Tracker options for the E2 ablations

Status: accepted

## Context
E2 ablates one tracker factor at a time. `tracking.tracker.Tracker` had three parameters
(`iou_threshold`, `max_age`, `min_hits`); the association measure (3D IoU), the box-size EMA
(alpha 0.3) and the constant-velocity motion model were fixed in the code.

## Decision
- New keyword parameters, defaults = the previous behaviour:
  - `association`: `"iou_3d"` (default) | `"bev_iou"` | `"center_distance"`. The IoU variants keep
    the Hungarian assignment maximising total IoU and accept a pair with IoU >= `iou_threshold`.
    `"center_distance"` minimises the total distance in the ground plane and accepts a pair within
    `max_center_distance[label]` (defaults Car 2.0 m, Pedestrian 1.0 m, Cyclist 1.5 m: chosen,
    not tuned; a class without a limit never matches); `iou_threshold` is not used there.
  - `size_ema`: `True` (default, EMA with `DIM_ALPHA = 0.3`, the coefficient that was hard-coded)
    | `False` (size of the last matched detection).
  - `motion_model`: `"constant_velocity"` (default) | `"static"` (Kalman transition = identity:
    the prediction stays where the track was; process noise still grows the uncertainty).
- Class matching is enforced in every mode (as before).
- **Regression guarantee**: `tests/test_tracking/test_tracker_regression.py` runs the tracker on a
  recorded input (60 frames of real detections of KITTI tracking 0001 and 80 synthetic frames) with
  the default and two other settings, with and without the new options spelled out at their
  defaults, and compares every output box (label, track id, all floats via `float.hex`) to the
  output recorded with the code before this change (commit ff87778). Unit tests per option:
  `tests/test_tracking/test_tracker_options.py`.
- `verification/cache.py` `TRACKER_PARAMS` is not extended: the application always uses the
  defaults, and adding keys would change every existing cache key of the application.

## Consequences
- Code version `experiments-v2.4`. The application, `evaluation/runner.py` and `pipeline/` call
  `Tracker()` and behave exactly as before.

## Implementation notes (moved from module docstrings, ADR 0045)

### `tracking/tracker.py`

```text
Multi-object tracker: Kalman prediction + Hungarian assignment on 3D IoU.

    tracker = Tracker()
    for frame in sequence:
        boxes = detector.predict(frame)
        tracked = tracker.update(boxes)      # same boxes, with stable track_id set

Options for the E2 ablations (ADR 0030); the defaults are the system's behaviour:
    association    "iou_3d" (default) | "bev_iou" | "center_distance"
    size_ema       True (default): box size = EMA of the matched detections (alpha DIM_ALPHA);
                   False: the size of the last matched detection
    motion_model   "constant_velocity" (default) | "static" (the Kalman filter predicts no motion:
                   the state transition is the identity, so a track is searched where it was last)
```
