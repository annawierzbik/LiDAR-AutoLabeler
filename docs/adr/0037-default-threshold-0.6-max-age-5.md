# 0037 Application defaults: detection score threshold 0.6, tracker max_age 5

Status: accepted (user decision of 2026-12-09)

## Context
The application ran with score threshold 0.5 and `Tracker(max_age=3)`, values set before any
experiment. The E3 joint grid on the v2 dev split (ADR 0034, selection rule committed before the grid
ran) chose score threshold 0.6, min_hits 3, max_age 5 (`results/E3/20261206-130834_e3_grid_thr0.6_mh3_ma5_a780e2.json`,
selection `20261206-135205_e3_joint_grid_selection_f47803`). The frozen test plan
(`experiments/configs/frozen_test_config.yaml`, tag experiments-v2.10) evaluated it once on the test
split next to the old defaults (configuration c, 0.5 / 3 / 3): `results/TEST/`.

## Decision
* **Score threshold 0.6** wherever the application or a CLI takes a default:
  `detection.paths.DEFAULT_SCORE_THRESHOLD = 0.6` (one constant), used by the default argument of
  `detection.detector.Detector`, `--threshold` of `pipeline/session_builder.py` (and so `make_args`,
  the API's openings and the worker jobs), `scripts/track_sequence.py`, `scripts/detect_frame.py`,
  `scripts/evaluate_all.py`, `scripts/evaluate_sequence.py`; `infra.settings.worker_score_threshold`
  (`LAL_WORKER_SCORE_THRESHOLD`) = 0.6, the same value (a test checks they agree).
* **`Tracker(max_age=5)`** (`tracking/tracker.py`). Unchanged: min_hits 3, iou_threshold 0.1, size EMA
  alpha 0.3 (`DIM_ALPHA`), association, motion model.
* Not changed: `DetectionEvaluator.summary(score_threshold=0.5)` and `evaluation.runner`'s raw detection
  threshold 0.1. The first is the score at which the evaluator reports precision / recall, not the
  application's detection threshold, and experiment code (`experiments/lib/repo_eval.py`) relies on it;
  the second is needed for AP over the whole score range.

## Experiments: results must not change
Every experiment script passes the detector threshold explicitly (`RAW_THRESHOLD` 0.1 or a config
value), so the Detector default does not reach any experiment. The tracker did: these configs had
`tracker: {}` (or `base_tracker: {}`) and so used `Tracker()` defaults. They now pin `max_age: 3`
explicitly (the default when they ran; min_hits and iou_threshold are unchanged defaults):
E0_leakage_tracking, E1_matching_check, E1_tracking, E2_tracker_ablation (`base_tracker`; the one-factor
grid is unchanged: its default is computed from `base_tracker`), E3_joint_grid (`base_tracker`, always
overridden by the grid, and `tau_fix_curve.tracker`), E3_threshold_effort, E4_nondeterminism,
E4_threshold_sweep, E4_tracking, E5_timing. The tracker input thresholds of these configs were already
explicit (0.5). The frozen test plan, E6, E7 and E8 give min_hits and max_age explicitly and need no change.

Checked: `tests/test_experiments/test_defaults_adr0037.py` (every pinned config builds a tracker with
max_age 3, min_hits 3, iou 0.1; no config has `tracker: {}`), and recomputing on the cached E1 dev
detections with the new code: E2 `default` (`20261206-123056_e2_default_a0e231`) and E3 `thr0.5`
(`20261206-125216_e3_thr0.5_e1c7f9`) give identical CLEAR MOT and effort counts (MOTA 51.52, IDS 78);
without the pin the same runs give MOTA 51.57, IDS 54.

## Consequences
* **Caches.** The application's detection-and-tracking cache stores its settings
  (`verification/cache.py`: score threshold and tracker parameters). With the new defaults the stored
  entries no longer match, so the application recomputes the detections and writes new entries next to
  the old ones; nothing is deleted, and the old entries are used again only by a run with the old
  settings. Exception (unchanged behaviour of `verification/cache.choose` / `choose_blob`): files written before
  the cache stored settings (no metadata) are still used, with a warning, for the KITTI split
  `training` or a folder with the crop `none` (`--fov none`), whatever their threshold. Experiment caches (`results/E*/cache`, threshold 0.1, no tracker parameters) are not affected.
* **Saved annotation sessions** are keyed by sequence, mode and frame range, not by the threshold; they
  stay and open as before. Only a new assisted opening detects with 0.6 / max_age 5.
* **Workers.** A job asks for the threshold of its arguments and a worker refuses a different one
  (`infra/worker_detector.py`). Jobs queued before the update carry 0.5 and fail on an updated worker
  (open again). A deployment that sets `LAL_WORKER_SCORE_THRESHOLD=0.5` in its own `.env` must remove
  it or set 0.6; `.env.example` does not set it.
* The command-line evaluation (`scripts/evaluate_all.py`, `evaluation/runner.py`) now evaluates the new
  defaults; numbers from it before this ADR were made with 0.5 / max_age 3.
