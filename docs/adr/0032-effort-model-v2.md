# 0032 Effort model v2: the cost of a missed object from the tool's operations

Status: accepted

## Context
The E3 effort model (v1, `experiments/lib/effort.py`, ADR 0031) charges a GT track that no predicted
track covers **one** operation (`n_add_tracks`), whatever its length, and every other uncovered GT box
one operation (`n_missing_boxes`). A 100-frame object that the detector never finds therefore costs
less than a 2-frame gap in a found track. On dev the minimum-effort rule picked threshold 0.9
(MOTA 24.40): high thresholds turn many partly found tracks into wholly missed ones, which v1 makes
cheap. The cost of a missed object has to come from what the annotation tool actually lets a person
do, not from the outcome we expect.

## What the tool does (code as of `experiments-v2.5`)
`verification/session.py`, `verification/interpolation.py`:
1. **Initial state (assisted mode).** `AnnotationSession.from_tracking` loads the tracker output
   (not cropped to the camera FOV) and calls `_fill_track` for every track: each hole of
   1..`MAX_GAP` = 3 frames between two key boxes of a track gets a linearly interpolated box
   (`fill_plan` / `interpolate_box`; heading the short way round). System boxes (`pending`) are key
   boxes.
2. **Add a box** (`add_manual`): one box in one frame, one undo step. With the track id of an existing
   track, the track is refilled in the same step, so holes of up to 3 frames between the new box and
   the track's other key boxes are interpolated at no extra operation.
3. **Copy to another frame** (`copy_to_frame`): calls `add_manual` with the copied box; one operation,
   the same transaction as an add.
4. **Edit** (`edit`): one operation; the edited box becomes a key box (`edited`) and the track is
   refilled.
5. **Accept / reject**, per box or per track (`accept_track`, `reject_track`, one operation for all
   still-pending boxes of a track from a frame on). Interpolated boxes need a decision like system
   boxes.
6. There is no operation that changes a box's track id.

## Decision
Effort model **v2** (`experiments/lib/effort_v2.py`), reported next to v1 (kept unchanged as
`effort_v1`). Unit weights, a count of operations, not time.

**Predictions.** The tracker output per frame, then the tool's initial fill (step 1, with the tool's
own `fill_plan` and `MAX_GAP`), then the camera-FOV crop of the evaluation (as in v1). v1 has no
initial fill.

**Matching** as in v1 (per-frame greedy 3D IoU >= tau_match, each predicted track assigned to the GT
track it matches most often, many-to-one). `n_delete`, `n_fix_boxes` and `n_id_switches` are defined
as in v1 and computed on the filled predictions.

**Missed boxes -> key boxes.** For every GT track, the frames where its box is not matched by its
assigned predicted track are *uncovered* (for a GT track no predicted track is assigned to, all its
frames). Uncovered frames are split into *runs*: maximal sets of consecutive frames in which the GT
track has a box and that box is uncovered. A run is bounded on each side by an *anchor* if the
neighbouring frame holds a covered box of the same GT track; otherwise that side is open (start or
end of the track, a frame without a GT box of the track, or a wholly missed track).

The annotator fills a run with key boxes (operation 2 or 3; an edit of a wrong interpolated or system
box, operation 4, costs the same one operation and leaves a key box in the same place). The cost of a
run is the **minimum number of key boxes** such that every frame of the run is either a key box or an
interpolated box that would be accepted without a fix:
* a key box is the GT box (the annotator's box is the reference);
* an anchor box is the box the covered frame ends up with: the predicted box if its IoU with the GT is
  >= tau_fix, otherwise the GT box (it was fixed, counted in `n_fix_boxes`);
* between two consecutive boxes at frames a < b (keys or anchors) the tool interpolates the
  b - a - 1 frames in between; this is allowed only if b - a - 1 <= `MAX_GAP` and every interpolated
  box has 3D IoU >= tau_fix (of the class) with the GT box of its frame. Otherwise more keys are
  needed;
* an open side needs a key box at the first (last) frame of the run; with anchors on both sides and a
  run the tool interpolates acceptably, the cost is 0.

The minimum is computed exactly by dynamic programming over the frames of the run (at most `MAX_GAP`
+ 1 predecessors per frame). A one-frame run with no anchors costs 1; a static object seen for L
frames with no detection costs ceil((L - 1) / (MAX_GAP + 1)) + 1 key boxes; a moving one costs more
when linear interpolation drifts below tau_fix.

`n_key_boxes` (the sum over runs) replaces `n_add_tracks` and `n_missing_boxes` in the cost; both are
still reported for comparison. `n_keys_copyable` counts the key boxes whose GT box has IoU >= tau_fix
with the GT box of the same track in the previous frame, i.e. where `copy_to_frame` without an edit
would do; it is information only (the same one operation, operation 3 = operation 2).

Cost v2 = `n_delete` + `n_fix_boxes` + `n_id_switches` + `n_key_boxes`.

**Baseline.** Labelling from scratch uses the same tool in manual mode (empty session, the same
interpolation): `n_manual_keys` = the v2 key-box cost of every GT track with no predictions.
`effort_ratio` (v2) = cost v2 / `n_manual_keys`. `effort_ratio_per_box` = cost v2 / `n_manual_boxes`
is reported to compare the scale with v1. Both denominators depend only on the GT, so they do not
change the ranking of configurations on the same split.

## What v2 does not count (same as v1)
* Accepting correct boxes (system or interpolated): one `accept_track` per track or one click per
  box; not counted, as in v1.
* Rejecting the boxes of an assigned predicted track in frames where they match no GT box, and boxes
  the tool interpolates into frames where the GT has no box of the track (occlusion holes).
* Changing a track id: there is no such operation (step 6); an identity switch is counted once, as in
  v1.
* Time: operations have unit weights; drawing, copying and editing are not equally fast. A time model
  needs the timing study, not this proxy.
These are limits of both models and are stated next to every effort number.

## Consequences
* E2 and E3 are recomputed on dev with both models; the E3 operating-point rule (lowest pooled effort
  ratio on dev; ties: higher MOTA, then lower threshold) is applied to each model separately and
  reported side by side. Test is not touched.
* v1 stays in code and its numbers in the earlier result files stay valid as v1 numbers.
* Tests: `tests/test_experiments/test_effort_v2.py` (run costs for static and moving objects, open and
  anchored runs, the initial fill, the manual baseline, v1 unchanged).
