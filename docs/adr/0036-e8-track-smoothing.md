# 0036 E8: offline track smoothing (RTS, constant box size) and the effort model v2.2; dev only

Status: accepted (protocol, user request of 2026-12-09); written and committed before any E8 run.
Closed after stage 1 (user decision of 2026-12-10): stage 2 is not run, see the last section.

## Context
The tracker (`tracking/tracker.py`) reports, per frame, the *filtered* state of a constant-velocity
Kalman filter (`tracking/kalman.py`) and a box size that is an EMA of the matched detections. On dev
the effort model v2.1 of configuration a spends 776 of 4178 operations on boxes below tau_fix
(E3 grid run `20261206-130834_e3_grid_thr0.6_mh3_ma5_a780e2`). An annotation tool works offline: the
whole track is known before a person sees it, so the track can be smoothed with future frames.
E8 measures whether that lowers the effort. The test split is not touched by E8.

## Decision: stage 1, offline smoothing (`experiments/lib/smoothing.py`, `experiments/run_e8_smoothing.py`)
* **What is smoothed:** after tracking, every reported (confirmed) track, i.e. the boxes the tracker
  returns for one track_id. Boxes are only changed, never added or removed (gap filling stays the
  tool's job: v2 / v2.1 apply `tool_initial_fill` to the smoothed tracks).
* **Measurements:** the detection matched to the track in each reported frame (for a track created in
  that frame, the detection it was created from). They are recorded by a subclass of the system's
  `Tracker` that only observes `_associate`; its output is checked to be identical to `Tracker`.
* **Variants, fixed before the run:**
  * `none`: the tracker output (must reproduce the E3 grid numbers exactly; the script stops otherwise);
  * `rts` (i): Rauch-Tung-Striebel smoother on x, y, z and heading with the tracker's own model:
    `BoxKalmanFilter` defaults (state x, y, z, heading, vx, vy, vz; dt = 1 frame; same F, Q, R and
    initial P; initial state = first measurement, as the tracker). Forward Kalman filter over every
    frame from the first to the last reported frame of the track (frames without a reported box are
    prediction-only steps), backward RTS pass, smoothed state written to the reported frames.
    Heading across +-pi: each measured heading is unwrapped to the angle closest to the prediction
    (as the tracker does), the state heading is kept continuous through both passes and normalised
    to (-pi, pi] only in the output. A detector flip by pi is not corrected. Box size: unchanged.
  * `median_size` (ii): position and heading unchanged; dx, dy, dz of every box of the track = the
    per-dimension median of the matched detections' sizes.
  * `rts_median_size` (iii): both.
* **Runs:** KITTI dev (11 sequences of `kitti_tracking_dev_test_v2.json:dev`), clean_666 detections
  from the E1 cache (camera crop), configurations a (score threshold 0.6, min_hits 3, max_age 5) and
  c (0.5 / 3 / 3) of the frozen plan, other tracker parameters default. Reported per variant: CLEAR MOT
  (MOTA, IDS, FP, FN, FRAG; match IoU 0.3, camera FOV filter as E1) and effort v2.1 with its parts
  (`n_fix_boxes`, `n_key_boxes`, `n_delete`, `n_reject_tracks`, `n_id_switches`, cost, manual keys,
  ratio) at the default tau_fix and at tau_fix -0.1 and +0.1 (all classes shifted, manual baseline
  recomputed, as the E3 stability check).
* **nuScenes, descriptive only:** the same variants on E7's setting (E6 cache, `aligned`, front wedge,
  keyframe evaluation, all classes and Car), clean_666 and SECOND, configurations a and c. The tracker
  and the smoother step in 10 Hz frames (dt = 1 frame, also across the parity restarts of ADR 0035);
  effort on keyframes is not comparable with KITTI (ADR 0035). Nothing is chosen on nuScenes.
* Stage 1 ends with a report; stage 2 starts only after the user agrees.

## Decision: selection rule for a possible test run (fixed now, before stage 1 runs)
Candidates: `rts`, `median_size`, `rts_median_size` with configuration a and clean_666 (the frozen
plan's chosen configuration); reference: `none`. All numbers pooled over the dev sequences, effort v2.1.
A smoothing variant qualifies if all of:
1. its effort v2.1 ratio at the default tau_fix is at least 2 % (relative) below `none`:
   ratio <= 0.98 x ratio(none);
2. its ratio is not above `none` at tau_fix -0.1 and at tau_fix +0.1;
3. its MOTA is at most 1.0 percentage point below `none`.
Among the qualifying variants choose the lowest ratio at the default tau_fix; ties: the simpler
variant (`median_size`, then `rts`, then `rts_median_size`). If none qualifies, no smoothing variant
is proposed for the test. Configuration c and nuScenes are reported, not used. Stage 2 does not change
this rule; if v2.2 should enter it, that is an amendment of this ADR committed before stage 2 runs.

**Test:** only through a separate frozen plan, after the user agrees, and marked in it and in its
result file as the **second use of the test split** (the first: `results/TEST`, experiments-v2.10).

## Plan: stage 2, effort model v2.2 (after the user agrees; details amended here before it runs)
v2.2 simulates correction with re-smoothing: a box the annotator corrects becomes an anchor (fixed at
its GT box), the track between anchors is smoothed again (RTS constrained to the anchors), the
simulated annotator corrects the worst box of the track (lowest IoU with its GT box), the track is
recomputed, until every box reaches IoU >= tau_fix. Compared with v2.1 on the same data (stage 1
variants, configurations a and c, dev). v2.1 stays in the code unchanged.

## Consequences
* The system's tracker, the application and the effort models v1 / v2 / v2.1 are not changed;
  smoothing lives in `experiments/lib/` until a separate decision moves it into the tool.
* One result file per E8 stage-1 run with the KITTI dev and the nuScenes parts and the outcome of the
  selection rule.

## Decision of 2026-12-10: E8 is closed after stage 1, stage 2 (v2.2) is not run
Result: `results/E8/20261209-194121_e8_smoothing_stage1_65ff48.json` (README in `results/E8/`). No
smoothing variant qualifies under the selection rule above, so nothing is proposed for the test and the
test split stays untouched by E8.

Reason for not running stage 2 (user decision): v2.2 changes only how boxes below tau_fix are
corrected, and those corrections are a minority of the cost. On KITTI dev, configuration a, effort v2.1
at the default tau_fix, the fixes are 703 to 776 of 4049 to 4178 operations (17 to 19 %, depending on
the variant); configuration c: 765 to 872 of 4201 to 4331 (18 to 20 %). Even if re-smoothing between
anchors saved every fix but the anchors themselves, the saving is bounded by that share, so v2.2 has
little potential. The bulk of the cost is key boxes (3114 to 3177 of the operations in configuration
a), i.e. objects and frames the tracker does not deliver.

The stage-2 plan above is kept as written, unrun. v2.1 stays the effort model; `experiments/lib/smoothing.py`
and the stage-1 script stay in `experiments/` and nothing moves into the application.

Direction for further work: the effort is dominated by missing boxes (key boxes), not by box
accuracy; further work should target what reduces them (detection recall, e.g. other models or
training data, and how the tool fills gaps), and box refinement only if a later
measurement shows the fix share grown.
