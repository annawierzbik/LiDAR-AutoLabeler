# 0001 Explicit-target actions; view state in the browser

Status: accepted (phase 1)

## Context
`ReviewService` wrapped a `ReviewController` whose current frame, selected box, class for new boxes
and "show rejected" flag lived in the API process. Actions were relative to that state (`accept` =
accept the server's selected box), so every tab of a session shared one cursor, and the API could
not run as several stateless replicas (phase 4).

## Decision
- Every web action names its target: `frame`, plus `index` (box actions), `track_id` (track
  actions) or `label` (`add`, `set_label`). Nothing on the server depends on a current frame or
  selection.
- View state (frame, selection, class for new boxes, show rejected) lives in `annotate.html`.
  Selection, frame stepping and playback are browser-only; playback reads `GET state?frame=`.
- `GET /api/s/<sid>/state?frame=N` returns all boxes of frame N (rejected ones included, each
  with its index `i`); the browser filters. `GET /api/s/<sid>/next_pending?frame=N` replaces the
  `next_pending` action.
- Action `view(frame)` only writes a `frame_change` event, so the event log used to measure
  annotation time keeps recording human navigation; playback does not log (as before).
- Responses are the state of the frame the action concerns plus `result` (e.g. `{frame, index}`
  of a new or copied box, `{count}` of a track action).
- The web service reuses `ReviewController`'s editing rules (nudge, resize, add, copy) by
  pointing a throw-away controller at the named box. (The desktop window that used the controller's
  cursor was removed later, ADR 0009.)

## Consequences
- The action API changed shape (no `select`, `goto`, `next`, `prev`, `select_next`,
  `select_prev`, `toggle_rejected`, `set_class`, `play_step`; new `view`, `set_label`).
- "Accept with nothing selected selects the first box to review" and the auto-advance after a
  decision are implemented in the browser (they were in the controller before).
- Box indices are per frame and can shift (rejecting a manual box removes it); the browser
  re-reads the frame from every response.
- The view state is kept per tab in `sessionStorage` (key `view:<sid>`), so a reload (F5) shows
  the same frame, selection, class and "show rejected" setting.
- Frame steps are relative to the frame being loaded, not to the last one shown, so quick key
  presses add up as they did with the server-side cursor; out-of-date answers are dropped.

## Implementation notes (moved from module docstrings, ADR 0045)

### `web/service.py`

```text
Web-facing operations on one annotation session (no HTTP and no drawing in here).

Stateless actions (docs/adr/0001-explicit-target-actions.md): every action names its target
(frame, and box index or track id where needed). The view state (current frame, selected box,
class for new boxes, whether rejected boxes are shown) lives in the browser.

A `ReviewService` lives for one request (docs/adr/0011): the manager loads the session document
from the SessionStore, the service runs one query or action and stores the result:
- a change of the annotations is saved with `expected_revision` = the revision that was loaded,
  so a concurrent writer is detected (RevisionConflict, HTTP 409) instead of being overwritten;
- events that change nothing (looking at a frame, playback start / stop / heartbeat) are only
  appended to the event log and never change the revision (docs/adr/0013).
```
