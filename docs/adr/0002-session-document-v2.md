# 0002 Session document v2: persisted revision and bounded undo history

Status: accepted (phase 1)

## Context
The session file (v1) stored annotations, the event log and the next track id. The revision
counter and the undo/redo stacks were memory-only: the revision restarted at 0 after every load and
the undo history was lost on restart. Optimistic locking (phase 2) needs a persisted revision, and
a stateless API (phase 4) must be able to undo after loading the session in another request or
replica.

## Decision
- File format version 2 adds `revision` and `undo` / `redo`: the last `UNDO_LIMIT = 50` steps each,
  a step being `{label, frames: {frame: [annotation]}}` (the frames as they were before the step).
- The in-memory stacks are bounded to the same 50 steps, so memory and file agree.
- The loader accepts v1 (revision 0, empty history) and v2; saving always writes v2.
- Writes stay atomic (temporary file in the same folder, fsync, `os.replace`;
  `infra.blob.atomic_write_text`).

## Consequences
- Undo works after a reload.
- Files grow with the history: at most 50 snapshots of the changed frames (a track action snapshots
  every frame it touched).
- Older versions of the program cannot read v2 files (they check `version == 1`).

## Implementation notes (moved from module docstrings, ADR 0045)

### `verification/session.py`

```text
State of one annotation/verification session (no GUI code in here).

Two modes share the same data model:
    assisted  every box found by detector + tracker starts as PENDING; the human
              accepts, rejects or edits it
    manual    nothing is pre-filled; the human draws every box (no detector needed)

Every change goes through a transaction, so undo/redo and the timestamped event log
(used to measure annotation time) work for all operations.

File format v2 also stores the revision (number of changes so far, used for optimistic locking)
and the last UNDO_LIMIT undo/redo steps, so undo keeps working after a reload. v1 files (no
revision, no history) still load: revision 0, empty history.

A frame's list may end with records that are not boxes: a dismissed hint (docs/adr/0041) is stored
there as `DismissedHint`, so undo / redo and the stores keep it with the frame. Every reader of boxes
goes through `annotations()` (or `_boxes`), which leaves the records out; records always follow the
boxes, so a box's index is its position in the list.
```
