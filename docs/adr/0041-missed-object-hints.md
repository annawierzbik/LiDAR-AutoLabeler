# 0041 Hints for missed objects in assisted mode

Status: **accepted** (user request of 2026-12-11; review of 2026-12-11: points 1-4 approved with
the additions below, point 5 changed to joining a track). Written before any code. Branch
`feature/missed-object-hints`, started from `feature/detector-selection`: it builds on ADR 0040
(model registry, model in the session identity, per-model cache and fingerprints). The code starts
only after ADR 0040 is implemented; merged into `main` after ADR 0040 and with all tests green.

## Context
E10 (ADR 0039, `results/E10/README.md`): of the objects the system misses, source A (detections of
the same model with score in [s_min, system threshold) that do not overlap the tracker output, BEV IoU
<= 0.1) covers 30.0 % on KITTI dev and 40.3 % on test at s_min 0.4, with 0.82 / 1.10 false hints per
frame (median 1); class of the hint agrees with the GT for 95 % of hits. Clusters (B) were too noisy.
The annotator today sees only the system's proposals; an object the tracker never confirmed has to be
found by eye.

## Decision

### 1. Source and computation (exactly E10 source A)
* **Hint candidates** of frame t: detections of the session's model with score in
  [the model's `hint_min_score`, the model's `score_threshold`) whose BEV IoU (`common.geometry.bev_iou`) with **every**
  box of the tracker output of frame t is <= 0.1, and whose center is in the detector's view (the
  resolved crop of the run: camera FOV with a calibration, `Calibration.in_image_fov`; the azimuth
  wedge without one; no filter for `none`). The tracker output is taken in that same view, as E10
  did (`filter_to_camera_fov` / wedge). The hint keeps the whole detection (box, label, score).
* The lower bound is the registry field **`hint_min_score`** of the model (ADR 0040, per model, like
  `score_threshold`), **0.4** for every model: E10 (ADR 0039) chose it on dev for clean PointPillars
  (the largest coverage at <= 1 false hint per frame); for the other models it is not tuned (ADR
  0040). There is no environment setting for it (the registry is the only source; a set
  `LAL_HINTS_MIN_SCORE` stops start-up with a message, like the removed settings of ADR 0040).
  `LAL_HINTS_ENABLED` (default true) turns the feature off completely (nothing computed, nothing
  shown, the UI hides its controls). The IoU limit 0.1 is fixed (E10).
* **Same pass, no second network run**: the detection job runs the network once with the model's
  score threshold set to its `hint_min_score` (0.4) and splits the detections: >= the system
  threshold go to the tracker (the proposals), the rest are hint candidates. The proposals are the
  same as with the network run at the system threshold: OpenPCDet's post-processing (score filter,
  top-k 4096, NMS, keep 500) removes a box only in favour of higher-scored boxes, which are present
  in both runs; this is also how E1-E10 produced their system output (cache at score >= 0.1, then
  thresholded). The integration test checks it on real frames (section Tests).
* **Cache**: hints are a separate entry next to the proposals,
  `<name>[_f<a>-<b>]_hints[_c<key>].json`, frames `[[{id, box, score}]]`, with the proposals'
  metadata (model hashes, threshold, tracker, FOV, split) plus
  `hints: {min_score, max_bev_iou_with_system: 0.1, source: "E10 A"}`. So hints are per model (ADR
  0040) and per lower threshold; a change of either never reuses an entry. The proposal entry and its
  metadata do not change, existing proposal caches stay valid.
* An opening whose proposals are cached but whose hints are not: a **hints-only** GPU job runs the
  network once at `hint_min_score` and uses the **cached** tracker output as the system (so the hints match the
  proposals the session shows); its proposals are discarded, nothing in the session changes.
* Sessions created before this ADR get hints when an entry for their model and range exists or is
  computed at their next opening (the same hints-only job); they never get proposals recomputed.
  If computing the hints fails (job error, model unavailable, worker gone), the session **opens
  without hints** and the client shows a message ("hints unavailable for this session"); the
  opening itself never fails because of hints. Nothing is cached after a failure, so the next
  opening tries again.
* Hint id: `<frame>:<k>`, k = position in the frame's list ordered by descending score (the cache
  entry is immutable, so ids are stable).

### 2. What the session shows
* A hint is **visible** in frame t unless (a) it is dismissed in this session or (b) its box has BEV
  IoU > 0.1 with **any** box of the session in frame t (pending, accepted, edited, manual,
  interpolated, rejected). (b) is recomputed at every read of a frame (state request), so a hint
  disappears as soon as a box is drawn, copied or accepted over it, and comes back if that box is
  undone. Rejected boxes count: a rejected proposal at the same place says "nothing to label here".
* Counters in the state: visible hints in the frame and in the whole session (recomputed with the
  state; the sequence counter is cheap: about one hint per frame on KITTI).
* Hints are never part of the session's boxes: not in `frames`, not in `stats`, not in
  `next_pending`, not in export, not in effort. They exist only in assisted mode (manual has no
  detector).
* Hints are **not pending decisions**: a frame whose boxes are all decided counts as reviewed
  (`frame_has_pending` false, skipped by `next_pending`) whatever its hints, and unseen or
  undismissed hints never block the export or anything else.

### 3. Display (`web/static/annotate.html`)
* A **marker, not a box**: a semi-transparent vertical column (cylinder, radius 0.4 m, from the
  bottom to the top of the hint's box) in the colour of the suggested class (Car / Pedestrian /
  Cyclist), dashed outline, never a wireframe cuboid; so it cannot be mistaken for a proposal. The
  selected hint is drawn brighter with a ring on the ground. Label in the side list:
  `hint · Car · 0.47`.
* `h`: show / hide all hints (client-side view setting, logged). `g`: next hint. With a hint
  selected, `a` / `Enter` accepts it and `r` / `Delete` dismisses it (the same keys as for boxes,
  applied to the selection). Counters `hints: 2 in frame, 37 in sequence` in the header. The key
  help and the README describe the new keys.

### 4. Actions (server side, `web/service.py` and `verification/session.py`)
* `next_hint(frame, after)`: the next visible hint in (frame, k) order after the current one,
  wrapping around like `next_pending`; the client goes to its frame and selects it.
* `accept_hint(frame, id)`: adds a box = the hint's detection box with status MANUAL and
  `source: "hint"` (a new optional field of `Annotation`, default `system` for system boxes and
  `manual` for drawn ones; stored only when not the default, so old sessions load unchanged).
  Exported like any manual box (the export does not read `source`); the session shows the origin
  (side list, state). The box **joins an existing track** when one fits, otherwise it gets a new
  track id (section 4a).
* `dismiss_hint(frame, id)`: hides the hint in this session. Stored **in the frame's data** as a
  record that is not a box (`{"dismissed_hint": id}` next to the annotations), so that undo / redo,
  the PostgreSQL frame rows and history rows (ADR 0011) work unchanged; every reader of boxes skips
  it (one accessor, tested). The record is never exported, is not a box in `stats`, and is not a
  pending decision (`frame_has_pending`, `next_pending` ignore it).
* Both are one transaction each: undo and redo as for any action.

### 4a. Joining a track when a hint is accepted
Hint h in frame t, suggested class c, BEV center p:
* **Candidates**: every track id of the session (system tracks, manual tracks, and tracks built by
  earlier accepted hints alike) that
  1. has a key box (status pending, accepted, edited or manual: `KEY_STATUSES`, i.e. not
     interpolated, not rejected) in some frame f with 1 <= |f - t| <= `MAX_GAP`
     (`verification.interpolation.MAX_GAP` = 3, the hole the interpolation fills);
  2. whose box in the nearest such frame (smallest |f - t|; on a tie before / after, the one with
     the smaller center distance) has label c and a BEV center within
     `tracking.tracker.DEFAULT_MAX_CENTER_DISTANCE[c]` of p (Car 2.0, Pedestrian 1.0, Cyclist
     1.5 m), the same gate the tracker uses;
  3. has no box other than a rejected one in frame t (one box per track and frame, the rule of
     `copy_to_frame`; an interpolated box of the track in t also excludes it).
* **Choice**: the candidate with the smallest center distance (step 2); on an exact tie the lower
  track id. No candidate: a new track id.
* The box is added with `add_manual(t, box, track_id=chosen)`: the interpolation of that track is
  recomputed in the same transaction (as for any added box), so holes of up to `MAX_GAP` frames
  between the new box and the track's other key boxes are filled with interpolated boxes, and one
  undo removes the box together with those interpolated boxes; redo restores both.
* Consecutive accepts of hints of the same object in frames t, t+1, ... therefore build one track:
  the second joins the track the first created.
* `hint_accept` logs the chosen track id and whether it joined an existing track or started a new one.

### 5. Event log (for the user study)
`hint_goto` (from next hint or a click), `hint_accept`, `hint_dismiss`, and `hints_toggle`
(visible on / off): each with the frame, hint id, suggested class and score. Accepting also logs
the index of the new box, its track id and `joined` (true / false). Undo / redo are logged as
today. A failed hint computation at opening is logged as `hints_unavailable` with the reason.

### 6. Boundaries
Hints never enter the export, never change proposals or their statuses, never run in manual mode,
and no hint becomes a box without the annotator's explicit accept. Nothing is exported about hints
apart from the event log.

## Tests
* Unit: the overlap filter (IoU 0.1 boundary, view filter, threshold split [0.4, 0.6)); hint hidden
  after a box is added over it, visible again after undo; accept and dismiss with undo / redo;
  `source` round trip and old sessions loading; dismissed records skipped by stats, next_pending,
  export; nothing about hints in the export; no hints in manual mode or with LAL_HINTS_ENABLED=false;
  a frame with only decided boxes and visible hints is not pending and the export is not blocked.
* Unit, joining a track (section 4a): the accepted box joins a system track (and the hole up to
  `MAX_GAP` is interpolated); consecutive accepts in frames t, t+1, t+2 build one track; a new track
  when no candidate fits (other class, center too far, gap > `MAX_GAP`, the track already has a box in
  t); the nearest center wins among several candidates; undo removes the box with its interpolated
  boxes and redo restores them.
* Integration: a failing hints-only job opens the session without hints, with the message, and the
  next opening tries again.
* Integration: one network pass gives proposals + hints; hints cache per model (FakeDetector as two
  models, ADR 0040) and per min score; hints-only job for a cached session uses the cached tracker
  output and leaves the proposals untouched.
* Proposals unchanged (gpu): on KITTI frames the detections >= 0.6 of a run at 0.4 equal those of a
  run at 0.6 (same boxes and scores; the same process).
* e2e: markers visible; `g` goes to a hint in another frame and selects it; accept creates a manual
  box with source hint and the marker disappears; `h` toggles visibility; counters.
* At the end the full suite, including `gpu`, `postgres` and `e2e`.

## Check against E10
On KITTI dev sequence **0001** (443 frames; fixed here, before the check; E4 measured detection
repeatability on it), model `pointpillars_clean` (= clean_666, the E10 system), threshold 0.6,
tracker defaults (min_hits 3, max_age 5 = E10 configuration (a)), camera crop:
1. the application's hint function applied to the E1 cached detections of 0001 gives exactly the E10
   hints of 0001 (`candidate_a` filtered at s_min 0.4): same frames, classes, boxes, scores;
2. the end-to-end detection job (network at 0.4, fresh process) gives the same hints as (1): same
   count, frames and classes, boxes and scores within 1e-4 (E4: separate processes differ in the
   6th-7th digit).
The result (counts per frame, differences) is written to `results/ADR0041/` and summarised here.

**Result (2026-12-12, `results/ADR0041/check_e10.json`, `scripts/check_hints_e10.py`):**
1. Passed: 832 hints from the application's function on the E1 cache, identical to the E10 hints of
   0001 (545 Car, 236 Pedestrian, 51 Cyclist in 375 frames).
2. Not met as written: the detection job gives 831 hints, another count in 7 of 443 frames, scores
   different by up to 5.9e-3. Cause: the E1 cache was made with `cudnn.benchmark = True` (all
   experiment runs, `experiments/lib/seeds.py`), the application's detector runs with PyTorch's cuDNN
   defaults; E4 measured this effect on 0001 (up to 0.006, 24 frames with another raw count). With
   benchmark on in the job's process (diagnosis only): 832 hints, the same frames and classes, scores
   within 6e-5, boxes within 1.84e-4 (the 6th-7th significant digit, slightly above 1e-4).
   The single pass itself does not change the proposals (gpu test: run at 0.4 vs 0.6 bit-identical in
   one process). The user accepted this result without changing the application (2026-12-12);
   recorded in `docs/known_issues.md`.

## Consequences
* A detection job keeps slightly more detections (score >= 0.4 instead of 0.6) and writes one more
  cache entry; the network runs once as before.
* Old proposal caches stay valid; hints for them cost one network pass, at the next opening.
* The user study can measure the use of hints from the event log.

## Review decisions (2026-12-11)
1. Keys `g` next hint, `h` show / hide, `a` / `r` on a selected hint: approved.
2. Rejected proposals also hide a hint at the same place: approved.
3. Dismissed hints as non-box records in the frame data: approved; the record is not exported, is
   not a pending decision, and unseen hints block neither a frame's review nor the export.
4. Hints for older sessions computed at their next opening: approved; on failure the session opens
   without hints, with a message.
5. Changed: an accepted hint joins an existing track of the same class with a key box within
   `MAX_GAP` frames and a center within the class gate, the nearest center first; otherwise a new
   track (section 4a).

## Implementation notes (moved from module docstrings, ADR 0045)

### `pipeline/hints_cache.py`

```text
The hints cache (docs/adr/0041): one entry next to the proposals of a detection run,
results/<name>[_f<a>-<b>]_hints[_c<key>].json = {start, stop, frames: [[{id, box, score}]], meta}.

`meta` = the proposals' metadata (model hashes, threshold, tracker, FOV, split) plus
`hints: {min_score, max_bev_iou_with_system, source}`; an entry is used only when all of it matches,
so hints are per model and per lower threshold. Entries are immutable (ids <frame>:<k> are stable).
```

### `verification/hints.py`

```text
Hints for objects the system missed (docs/adr/0041; E10 source A of ADR 0039). No torch, no GUI.

A hint candidate of frame t is a detection of the session's model with score in
[hint_min_score, score_threshold) whose BEV IoU with every box of the tracker output of frame t is
<= MAX_BEV_IOU_WITH_SYSTEM and whose center is in the detector's view; the tracker output is taken in
that same view (E10). A hint is shown in a session frame unless it was dismissed there or a box of the
session in that frame (any status) overlaps it with BEV IoU > MAX_BEV_IOU_WITH_SYSTEM.

    view = view_mask(fov, calib)                       # "camera" / "azimuth:<deg>" / "none"
    hints = hint_candidates(dets, tracked, 0.6, 0.4, view)
    visible_hints(frame_hints, session_boxes, dismissed_ids)
    choose_track(session, frame, hint_box)             # section 4a: (track id, joined)
```
