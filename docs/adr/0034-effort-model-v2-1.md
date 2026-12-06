# 0034 Effort model v2.1: reject a track and draw it again; joint grid selection rule

Status: accepted

## Context
ADR 0032 states the principle of the effort model: the cost of turning the predictions into the GT
is the cheapest sequence of real operations of the annotation tool. v2 applied it to missed objects
(key boxes plus the tool's interpolation) but still corrects every predicted track frame by frame:
one edit per box with IoU < tau_fix. On dev at threshold 0.5 these fixes are the largest part of the
v2 cost (2460 of 5099 operations). For a track that is slightly off in every frame this is not the
cheapest sequence: the tool has `reject_track` (`verification/session.py`, one operation for all
still-pending boxes of a track), after which the object can be drawn again with key boxes, which the
tool interpolates.

## Decision: effort model v2.1 (`experiments/lib/effort_v21.py`)
Same inputs, matching and baseline as v2 (tool's initial fill, FOV crop, v1 matching, manual
baseline = key boxes for the tool without predictions). The difference is per GT track g with
assigned predicted tracks P(g) (many-to-one, as in v1):

    cost(g) = min over R subset of P(g) of   |R|                    reject_track, one per rejected track
                                           + fixes(P(g) - R)        boxes of kept tracks with IoU < tau_fix
                                           + switches(P(g) - R)     changes of the covering kept track
                                           + keys(P(g) - R)         key boxes of the runs left uncovered

`keys` is the v2 run cost (exact DP over key boxes; anchors are the frames covered by kept tracks,
the predicted box if IoU >= tau_fix, else the fixed GT box). Rejecting a track turns its frames into
uncovered frames, so they merge with neighbouring gaps and are drawn again exactly like a missed
object. R = {} is the v2 cost (recorded as `v2_cost`; a test checks it equals `effort_v2`). The
decision is taken jointly over the tracks of one GT track because rejecting one track changes the
runs and anchors of the others; per predicted track separately the choice would not be defined.
Exact over all subsets when |P(g)| <= 10 (on dev the largest P(g) is far below; the count of GT
tracks solved greedily is recorded as `n_greedy_gt_tracks`), otherwise greedy removal while the cost
drops. Ties: fewer rejections. `n_delete` (predicted tracks assigned to no GT track) is unchanged.

Cost v2.1 = `n_delete` + `n_reject_tracks` + `n_fix_boxes` + `n_id_switches` + `n_key_boxes`, unit
weights; ratio = cost / `n_manual_keys`. v1 and v2 stay in code and are reported next to v2.1.

**Not modelled (still upper bounds):** `reject_track` from a frame on (rejecting only the tail of a
track, also one operation); accepting correct boxes; rejecting unmatched boxes inside a kept track;
time per operation.

## Manual baseline under tau_fix changes
The manual baseline is computed with the same thresholds as the assisted cost, so it is recomputed
for every tau_fix (v2 already did; E3 sensitivity at threshold 0.7: 5907 / 5945 / 6071 key boxes for
tau_fix shifted by -0.1 / 0 / +0.1). The joint grid reports the curve of assisted cost and manual
baseline over tau_fix for the default configuration.

## Selection rule for the test configuration (fixed before the grid runs)
In `experiments/configs/E3_joint_grid.yaml`, committed before the run: among the configurations of
the dev grid score threshold {0.5, 0.6, 0.7, 0.8} x min_hits {3, 5} x max_age {2, 3, 5} (default
association) whose pooled effort v2.1 ratio is <= 1.02 x the minimum, choose the highest pooled MOTA;
ties: lower ratio, lower threshold, min_hits, max_age. Stability is reported, not used to choose:
other tolerances (0, 1, 3, 5 %), leave one dev sequence out, tau_fix shifted by -0.1 and +0.1.

## Consequences
* E2 and E3 are recomputed with v1, v2 and v2.1 on dev (CPU); the grid runs after the E4 GPU queue
  so it does not disturb the E4 timings.
* `experiments/configs/frozen_test_config.yaml` takes the grid's choice with status `proposed`; the
  test split is not touched until it is approved.
* Tests: `tests/test_experiments/test_effort_v21.py`.
