"""Web-facing operations on one annotation session (no HTTP and no drawing in here).

Stateless actions (docs/adr/0001-explicit-target-actions.md): every action names its target
(frame, and box index or track id where needed). The view state (current frame, selected box,
class for new boxes, whether rejected boxes are shown) lives in the browser.

A `ReviewService` lives for one request (docs/adr/0011): the manager loads the session document
from the SessionStore, the service runs one query or action and stores the result:
- a change of the annotations is saved with `expected_revision` = the revision that was loaded,
  so a concurrent writer is detected (RevisionConflict, HTTP 409) instead of being overwritten;
- events that change nothing (looking at a frame, playback start / stop / heartbeat) are only
  appended to the event log and never change the revision (docs/adr/0013).
"""
from __future__ import annotations

import numpy as np

from export import ExportResult, export_session
from infra.points import PointCache, PointSource
from infra.sessions import SessionStore
from verification.controller import CLASSES, ReviewController
from verification.edit_steps import (
    MOVE_STEP,
    ROT_STEP,
    SIZE_STEP,
    Z_STEP,
)
from verification.session import AnnotationSession

NUDGES = {
    "forward": {"dx": MOVE_STEP}, "back": {"dx": -MOVE_STEP},
    "left": {"dy": MOVE_STEP}, "right": {"dy": -MOVE_STEP},
    "up": {"dz": Z_STEP}, "down": {"dz": -Z_STEP},
    "rotate_left": {"dheading": ROT_STEP}, "rotate_right": {"dheading": -ROT_STEP},
}
RESIZES = {
    "length_minus": {"dlength": -SIZE_STEP}, "length_plus": {"dlength": SIZE_STEP},
    "width_minus": {"dwidth": -SIZE_STEP}, "width_plus": {"dwidth": SIZE_STEP},
    "height_minus": {"dheight": -SIZE_STEP}, "height_plus": {"dheight": SIZE_STEP},
}
LOG_ONLY = ("view", "playback_start", "playback_stop", "playback_tick")           # append-only events
HINT_LOG_ONLY = ("hint_goto", "hints_toggle")                                      # append-only, hints (ADR 0041)
HINT_ACTIONS = ("hint_accept", "hint_dismiss")                                     # need frame + hint id
BOX_ACTIONS = ("accept", "reject", "copy_next", "set_label", *NUDGES, *RESIZES)   # need frame + index
TRACK_ACTIONS = ("accept_track", "reject_track")                                   # need track_id
ACTIONS = (*LOG_ONLY, *HINT_LOG_ONLY, "add", "undo", "redo", *BOX_ACTIONS, *TRACK_ACTIONS, *HINT_ACTIONS)


class UnknownAction(KeyError):
    """`act` was called with a name that is not an action."""


def point_bytes(points: PointSource, cache: PointCache | None, cache_key, index: int) -> bytes:
    """Raw little-endian float32 (N, 3) x y z of frame `index` of a point source."""
    if cache is not None:
        hit = cache.get((cache_key, index))
        if hit is not None:
            return hit
    xyz = np.asarray(points.xyz(index), dtype="<f4")
    data = np.ascontiguousarray(xyz[:, :3]).tobytes()
    if cache is not None:
        cache.put((cache_key, index), data)
    return data


def _model_name(model: str | None) -> str | None:
    """Display name of a registry model id ("unknown model" for a session whose model is unknown)."""
    if model is None:
        return None
    from detection.registry import get_registry

    return get_registry().name_of(model)


class ReviewService:
    def __init__(self, session: AnnotationSession, store: SessionStore, key: str, points: PointSource,
                 sequence=None, point_cache: PointCache | None = None, hints: list | None = None,
                 hints_message: str | None = None, hints_enabled: bool = False) -> None:
        """`session` as loaded from `store` for this request. `sequence` (a SequenceLoader /
        FolderSequence) is only used by `export` for frame names and calibration. `hints`: the hint
        boxes of every session frame (docs/adr/0041), None when the session has none;
        `hints_message` says why (shown by the client); `hints_enabled` = LAL_HINTS_ENABLED and an
        assisted session."""
        self.session = session
        self.store, self.key = store, key
        self.points_source = points
        self.sequence = sequence
        self.point_cache = point_cache
        self.loaded_revision = session.revision
        self.save_error: str | None = None   # shown in the browser when storing failed (disk full, ...)
        self.hints_enabled = hints_enabled and session.mode == "assisted"
        self.hints = hints if self.hints_enabled else None
        self.hints_message = hints_message if self.hints_enabled else None

    # ------------------------------------------------------------------ queries
    def _frame(self, frame) -> int:
        if frame is None:
            raise ValueError("this action needs the field 'frame'")
        frame = int(frame)
        if not 0 <= frame < self.session.num_frames:
            raise ValueError(f"frame {frame} out of range 0..{self.session.num_frames - 1}")
        return frame

    def state(self, frame: int = 0) -> dict:
        """Everything the page shows for `frame`: all its boxes (rejected ones included, with their
        index `i`), review statistics and the per-frame marks of the timeline."""
        frame = self._frame(frame)
        s = self.session
        return {
            "sequence": s.sequence,
            "mode": s.mode,
            "model": s.model,
            "model_name": _model_name(s.model),
            "frame": frame,
            "num_frames": s.num_frames,
            "revision": s.revision,
            "classes": list(CLASSES),
            "stats": s.stats(),
            "frame_marks": self._frame_marks(),
            "save_error": self.save_error,
            "annotations": [
                {"i": i, "x": a.box.x, "y": a.box.y, "z": a.box.z, "dx": a.box.dx, "dy": a.box.dy,
                 "dz": a.box.dz, "heading": a.box.heading, "label": a.box.label, "score": a.box.score,
                 "track_id": a.box.track_id, "status": a.status.value, "source": a.origin}
                for i, a in enumerate(s.annotations(frame))
            ],
            **self._hint_state(frame),
        }

    # ------------------------------------------------------------ hints (docs/adr/0041)
    def visible_hints(self, frame: int) -> list[tuple[str, object]]:
        """(id, box) of the hints shown in a frame: not dismissed, no box of the session over them."""
        from verification.hints import visible_hints

        if self.hints is None or frame >= len(self.hints):
            return []
        s = self.session
        return visible_hints(frame, self.hints[frame], [a.box for a in s.annotations(frame)], s.dismissed_hints(frame))

    def _hint_state(self, frame: int) -> dict:
        out = {"hints_enabled": self.hints_enabled, "hints_message": self.hints_message}
        if not self.hints_enabled:
            return out
        shown = self.visible_hints(frame)
        total = sum(len(self.visible_hints(f)) for f in range(self.session.num_frames)) if self.hints is not None else 0
        return {**out, "hints": [{"id": h, "x": b.x, "y": b.y, "z": b.z, "dx": b.dx, "dy": b.dy, "dz": b.dz,
                                  "heading": b.heading, "label": b.label, "score": b.score} for h, b in shown],
                "hint_counts": {"frame": len(shown), "sequence": total}}

    def _hint(self, frame: int, hint) -> object:
        """The box of a visible hint of `frame`; ValueError for an unknown or hidden one."""
        if hint is None:
            raise ValueError("this action needs the field 'hint'")
        found = dict(self.visible_hints(frame)).get(str(hint))
        if found is None:
            raise ValueError(f"no visible hint {hint} in frame {frame}")
        return found

    def next_hint(self, frame: int, after: str | None = None) -> dict | None:
        """The next visible hint after `after` (or from `frame` on), wrapping: {"frame", "hint"} or None."""
        from verification.hints import next_hint

        frame = self._frame(frame)
        if self.hints is None:
            return None
        found = next_hint({f: [h for h, _ in self.visible_hints(f)] for f in range(self.session.num_frames)},
                          frame, after)
        return None if found is None else {"frame": found[0], "hint": found[1]}

    def _frame_marks(self) -> list[int]:
        """One value per frame for the timeline: 0 = no boxes, 1 = boxes still to review, 2 = all reviewed."""
        s = self.session
        return [1 if s.frame_has_pending(f) else (2 if s.annotations(f) else 0) for f in range(s.num_frames)]

    def next_pending(self, frame: int) -> int | None:
        """First frame after `frame` (wrapping around) that still has boxes to review."""
        return self.session.next_pending_frame(self._frame(frame))

    def export(self, fmt: str, include_unreviewed: bool = False, include_empty: bool = False) -> ExportResult:
        """Verified boxes as label files. Raises export.ExportError if the format is not possible here."""
        return export_session(self.session, self.sequence, fmt, include_unreviewed, include_empty)

    def points(self, frame: int) -> bytes:
        """Raw little-endian float32 (N, 3) x y z of one session frame."""
        if not 0 <= frame < self.session.num_frames:
            raise IndexError(frame)
        return point_bytes(self.points_source, self.point_cache, self.key, self.session.frame_offset + frame)

    # ------------------------------------------------------------------ actions
    def act(self, name: str, frame: int | None = None, index: int | None = None,
            track_id: int | None = None, label: str | None = None, hint: str | None = None,
            visible: bool | None = None) -> dict:
        """Run one named action and return the state of the frame it concerns, plus "result".

            view                 frame              log that the human looked at `frame` (no change)
            playback_start, playback_stop, playback_tick   frame   log playback (no change); the
                                                    browser sends a tick every 10 s while playing
            accept, reject       frame, index
            accept_track, reject_track   track_id   every box of the track that still needs a decision
            undo, redo           frame (whose state is returned)
            add                  frame, label       a new box of class `label`; result {"frame", "index"}
            copy_next            frame, index       copy into frame + 1; result {"frame", "index"} (or
                                                    {"copied": false} on the last frame / track already there)
            set_label            frame, index, label
            forward ... rotate_right, length_minus ... height_plus   frame, index (fixed steps)
            hint_goto            frame, hint        log that the annotator went to a hint (no change)
            hints_toggle         frame, visible     log showing / hiding the hints (no change)
            hint_accept          frame, hint        the hint's box as a human box (source hint), joining a
                                                    track when one fits; result {"frame", "index", "track_id", "joined"}
            hint_dismiss         frame, hint        hide the hint in this session (undoable)

        Raises UnknownAction for unknown names, ValueError for missing or invalid arguments and
        infra.sessions.RevisionConflict when the session was changed by someone else meanwhile."""
        if name not in ACTIONS:
            raise UnknownAction(name)
        frame = self._frame(frame)
        if name in BOX_ACTIONS:
            index = self._index(frame, index)
        if name in HINT_ACTIONS or name in HINT_LOG_ONLY:
            result = self._run_hint(name, frame, hint, visible)
        else:
            result = self._run(name, frame, index, track_id, label)
        self._store()
        return {**self.state(result.get("frame", frame) if result else frame), "result": result}

    def _index(self, frame: int, index) -> int:
        if index is None:
            raise ValueError("this action needs the field 'index'")
        index = int(index)
        n = len(self.session.annotations(frame))
        if not 0 <= index < n:
            raise ValueError(f"no box {index} in frame {frame} (it has {n})")
        return index

    def _at(self, frame: int, index: int | None = None) -> ReviewController:
        """A controller pointed at `frame` / `index`, to reuse its editing rules."""
        c = ReviewController(self.session)
        c.frame, c.selected = frame, index
        return c

    def _run(self, name, frame, index, track_id, label) -> dict | None:
        s = self.session
        if name == "view":
            s.log("frame_change", frame=frame)
        elif name in LOG_ONLY:
            s.log(name, frame=frame)
        elif name in ("accept", "reject"):
            getattr(s, name)(frame, index)
        elif name in TRACK_ACTIONS:
            if track_id is None:
                raise ValueError("this action needs the field 'track_id'")
            return {"count": getattr(s, name)(int(track_id))}
        elif name in ("undo", "redo"):
            return {"step": getattr(s, name)()}
        elif name == "add":
            return {"frame": frame, "index": self._at(frame).add_box(self._label(label))}
        elif name == "copy_next":
            c = self._at(frame, index)
            if not c.copy_selected_to_next_frame():
                return {"copied": False}
            return {"frame": c.frame, "index": c.selected}
        elif name == "set_label":
            s.edit(frame, index, label=self._label(label))
        elif name in NUDGES:
            return {"changed": self._at(frame, index).nudge(**NUDGES[name])}
        else:
            return {"changed": self._at(frame, index).resize(**RESIZES[name])}
        return None

    def _run_hint(self, name, frame, hint, visible) -> dict | None:
        s = self.session
        if not self.hints_enabled:
            raise ValueError("hints are off for this session")
        if name == "hints_toggle":
            s.log("hints_toggle", frame=frame, visible=bool(visible))
            return None
        box = self._hint(frame, hint)
        detail = {"hint": str(hint), "label_name": box.label, "score": box.score}
        if name == "hint_goto":
            s.log("hint_goto", frame=frame, **detail)
            return None
        if name == "hint_dismiss":
            s.dismiss_hint(frame, str(hint), label_name=box.label, score=box.score)
            return None
        return {"frame": frame, **s.accept_hint(frame, str(hint), box, box.score)}

    @staticmethod
    def _label(label) -> str:
        if label not in CLASSES:
            raise ValueError(f"unknown class {label!r} (use one of {', '.join(CLASSES)})")
        return label

    def _store(self) -> None:
        """Save a changed document with the loaded revision as the expected one, or only append the
        events of this request. OSError -> save_error; RevisionConflict propagates (HTTP 409)."""
        s = self.session
        try:
            if s.revision != self.loaded_revision:
                self.store.save(self.key, s, expected_revision=self.loaded_revision)
                self.loaded_revision = s.revision
            elif s.events:
                self.store.append_events(self.key, s.events)
            s.events = []
            self.save_error = None
        except OSError as exc:
            self.save_error = f"Could not save the session {self.key}: {exc}"
            print(f"WARNING: {self.save_error}")
