"""State of one annotation/verification session (no GUI code in here).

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
"""
from __future__ import annotations

import contextlib
import itertools
import json
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from pathlib import Path

from common.boxes import BoundingBox3D
from infra.blob import atomic_write_text
from verification.interpolation import MAX_GAP, fill_plan

SESSION_VERSION = 2
READABLE_VERSIONS = (1, 2)
UNDO_LIMIT = 50  # undo (and redo) steps kept in memory and in the file
EDITABLE_FIELDS = ("x", "y", "z", "dx", "dy", "dz", "heading", "label")


class Status(str, Enum):
    PENDING = "pending"    # produced by the system, not looked at yet
    ACCEPTED = "accepted"  # system box confirmed unchanged
    REJECTED = "rejected"  # system box thrown away
    EDITED = "edited"      # system box corrected by the human
    MANUAL = "manual"      # box created by the human
    INTERPOLATED = "interpolated"  # filled in between two key boxes of a track, waiting for a decision


_STATUS = {s.value: s for s in Status}   # faster than Status(value) when loading thousands of boxes
INCLUDED = (Status.ACCEPTED, Status.EDITED, Status.MANUAL)  # these end up in the exported labels
NEEDS_REVIEW = (Status.PENDING, Status.INTERPOLATED)         # the human still has to look at these
KEY_STATUSES = (Status.PENDING, Status.ACCEPTED, Status.EDITED, Status.MANUAL)  # interpolation anchors


@dataclass(frozen=True)
class Annotation:
    box: BoundingBox3D
    status: Status = Status.PENDING
    # where the box came from when not the default (system for system boxes, manual for drawn ones):
    # "hint" = an accepted hint (docs/adr/0041); stored only when set, so old sessions load unchanged
    source: str | None = None

    def with_status(self, status: Status) -> Annotation:
        return replace(self, status=status)

    @property
    def origin(self) -> str:
        return self.source or ("manual" if self.status is Status.MANUAL else "system")

    def to_dict(self) -> dict:
        # the same dict as {"box": dataclasses.asdict(self.box), ...}, built directly: asdict
        # deep-copies field by field and was most of the time spent saving a session
        b = self.box
        d = {"box": {"x": b.x, "y": b.y, "z": b.z, "dx": b.dx, "dy": b.dy, "dz": b.dz, "heading": b.heading,
                     "label": b.label, "score": b.score, "track_id": b.track_id},
             "status": self.status.value}
        if self.source is not None:
            d["source"] = self.source
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Annotation:
        return cls(BoundingBox3D(**d["box"]), _STATUS[d["status"]], d.get("source"))


@dataclass(frozen=True)
class DismissedHint:
    """A hint the annotator dismissed in this frame (docs/adr/0041): not a box, never exported, not a
    pending decision; kept in the frame's list after its boxes."""
    hint: str

    def to_dict(self) -> dict:
        return {"dismissed_hint": self.hint}


def item_from_dict(d: dict):
    """An element of a frame's list: an Annotation or a DismissedHint record."""
    return DismissedHint(d["dismissed_hint"]) if "dismissed_hint" in d else Annotation.from_dict(d)


def _put(items: list, ann: Annotation) -> None:
    """Append a box before the records of a frame's list."""
    i = next((k for k, x in enumerate(items) if not isinstance(x, Annotation)), len(items))
    items.insert(i, ann)


@dataclass
class Event:
    t: float
    action: str
    frame: int | None = None
    detail: dict = field(default_factory=dict)


class AnnotationSession:
    def __init__(
        self,
        sequence: str,
        num_frames: int,
        mode: str = "assisted",
        frame_offset: int = 0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if mode not in ("assisted", "manual"):
            raise ValueError("mode must be 'assisted' or 'manual'")
        self.sequence = sequence
        self.num_frames = num_frames
        self.mode = mode
        self.frame_offset = frame_offset  # session frame i == sequence frame i + offset
        self._clock = clock
        self.frames: dict[int, list[Annotation]] = {i: [] for i in range(num_frames)}
        self.events: list[Event] = []
        self._undo: list[tuple[str, dict[int, list[Annotation]]]] = []
        self._redo: list[tuple[str, dict[int, list[Annotation]]]] = []
        self._next_track_id = 0
        self.max_gap = MAX_GAP  # longest hole in a track that gets filled automatically
        self.revision = 0  # bumped by every change of the annotations (edit, undo, ...) -> autosave trigger
        # which model produced the system boxes: {"detector_config_hash", "checkpoint_hash",
        # "score_threshold"} of the detection-cache entry the session was built from; None for a
        # manual session (no detector) and for sessions stored before it was recorded
        self.detector: dict | None = None
        # registry id of that model (docs/adr/0040); "unknown" when it could not be recovered for a
        # session stored before it was recorded; None for a manual session
        self.model: str | None = None
        # What changed since the session was loaded, for stores that write only the difference
        # (PgSessionStore: frame rows and history rows). Whole-document stores ignore them.
        self.dirty_frames: set[int] = set()
        self.history_ops: list[tuple] = []   # ("push", "undo"|"redo", step) | ("pop", "undo"|"redo") | ("clear", "redo")

    @classmethod
    def from_tracking(
        cls,
        sequence: str,
        results: Sequence[Sequence[BoundingBox3D]],
        mode: str = "assisted",
        frame_offset: int = 0,
        clock: Callable[[], float] = time.time,
    ) -> AnnotationSession:
        """`results[i]` = tracked boxes (with track_id) of session frame i. In manual mode
        they are ignored: the session starts empty."""
        s = cls(sequence, len(results), mode, frame_offset, clock)
        if mode == "assisted":
            for i, boxes in enumerate(results):
                s.frames[i] = [Annotation(b) for b in boxes]
                for b in boxes:
                    if b.track_id is not None:
                        s._next_track_id = max(s._next_track_id, b.track_id + 1)
            for tid in s._track_ids():
                s._fill_track(tid)   # initial state, not an undoable user action
        s.log("session_start", mode=mode)
        return s

    # ------------------------------------------------------------------ reading
    def _boxes(self, frame: int) -> list[Annotation]:
        """The boxes of a frame (its records left out); index = position in the frame's list."""
        return [a for a in self.frames[frame] if isinstance(a, Annotation)]

    def annotations(self, frame: int) -> list[Annotation]:
        return self._boxes(self._check(frame))

    def dismissed_hints(self, frame: int) -> set[str]:
        """Ids of the hints dismissed in a frame (docs/adr/0041)."""
        return {x.hint for x in self.frames[self._check(frame)] if isinstance(x, DismissedHint)}

    def final_boxes(self, frame: int, include_pending: bool = False) -> list[BoundingBox3D]:
        keep = INCLUDED + ((Status.PENDING,) if include_pending else ())
        return [a.box for a in self.annotations(frame) if a.status in keep]

    def stats(self) -> dict:
        counts = {s.value: 0 for s in Status}
        for f in self.frames:
            for a in self._boxes(f):
                counts[a.status.value] += 1
        total = sum(counts.values())
        reviewed = total - counts["pending"] - counts["interpolated"]
        return {**counts, "total": total, "reviewed": reviewed,
                "reviewed_fraction": reviewed / total if total else 1.0}

    def frame_has_pending(self, frame: int) -> bool:
        return any(a.status in NEEDS_REVIEW for a in self.annotations(frame))

    def next_pending_frame(self, frame: int) -> int | None:
        """First frame after `frame` (wrapping around) that still has pending boxes."""
        order = list(range(frame + 1, self.num_frames)) + list(range(frame + 1))
        return next((f for f in order if self.frame_has_pending(f)), None)

    def new_track_id(self) -> int:
        tid = self._next_track_id
        self._next_track_id += 1
        return tid

    # ------------------------------------------------------------ transactions
    def _check(self, frame: int) -> int:
        if not 0 <= frame < self.num_frames:
            raise IndexError(f"frame {frame} out of range 0..{self.num_frames - 1}")
        return frame

    def _item(self, frame: int, idx: int) -> Annotation:
        anns = self.annotations(frame)
        if not 0 <= idx < len(anns):
            raise IndexError(f"no annotation {idx} in frame {frame}")
        return anns[idx]

    @contextlib.contextmanager
    def _transaction(self, label: str, frames: Iterable[int], refill_track: int | None = None,
                     **detail) -> Iterator[None]:
        """Undo/redo + event-log wrapper. With `refill_track` the interpolated boxes of that track
        are recomputed after the change, inside the same undo step."""
        frames = sorted(set(frames)) if refill_track is None else list(range(self.num_frames))
        before = {f: list(self.frames[f]) for f in frames}
        yield
        if refill_track is not None:
            self._fill_track(refill_track)
        changed = [f for f in frames if self.frames[f] != before[f]]
        if changed:
            step = (label, {f: before[f] for f in changed})
            self._undo.append(step)
            del self._undo[:-UNDO_LIMIT]
            self.history_ops.append(("push", "undo", step))
            if self._redo:
                self.history_ops.append(("clear", "redo"))
            self._redo.clear()
            self.dirty_frames.update(changed)
            self.revision += 1
            self.log(label, frame=changed[0] if len(changed) == 1 else None, **detail)

    # ---------------------------------------------------------- gap filling
    def _track_ids(self) -> list[int]:
        return sorted({a.box.track_id for f in self.frames for a in self._boxes(f)
                       if a.box.track_id is not None})

    def _fill_track(self, track_id: int) -> None:
        """Recompute the INTERPOLATED boxes of one track (in place, not undoable by itself)."""
        keys: dict[int, BoundingBox3D] = {}
        blocked = set()  # frames where the track already has a real (or rejected) box
        for f in self.frames:
            for a in self._boxes(f):
                if a.box.track_id != track_id or a.status is Status.INTERPOLATED:
                    continue
                blocked.add(f)
                if a.status in KEY_STATUSES:
                    keys.setdefault(f, a.box)
        plan = fill_plan(keys, self.max_gap)
        for f, anns in self.frames.items():
            new = [a for a in anns if not (isinstance(a, Annotation) and a.box.track_id == track_id
                                           and a.status is Status.INTERPOLATED)]
            if f in plan and f not in blocked:
                _put(new, Annotation(plan[f], Status.INTERPOLATED))
            if new != anns:
                self.frames[f] = new

    def fill_gaps(self) -> int:
        """Fill every hole (up to `max_gap` frames) of every track. Returns how many boxes were added."""
        before = sum(a.status is Status.INTERPOLATED for f in self.frames for a in self._boxes(f))
        with self._transaction("fill_gaps", range(self.num_frames)):
            for tid in self._track_ids():
                self._fill_track(tid)
        return sum(a.status is Status.INTERPOLATED for f in self.frames for a in self._boxes(f)) - before

    # --------------------------------------------------------------- operations
    def accept(self, frame: int, idx: int) -> None:
        a = self._item(frame, idx)
        with self._transaction("accept", [frame], index=idx, track_id=a.box.track_id):
            if a.status in (Status.PENDING, Status.INTERPOLATED, Status.REJECTED):
                self.frames[frame][idx] = a.with_status(Status.ACCEPTED)

    def reject(self, frame: int, idx: int) -> None:
        a = self._item(frame, idx)
        with self._transaction("reject", [frame], refill_track=a.box.track_id,
                               index=idx, track_id=a.box.track_id):
            if a.status is Status.MANUAL:
                del self.frames[frame][idx]            # a rejected human box is simply gone
            else:
                self.frames[frame][idx] = a.with_status(Status.REJECTED)

    def _set_track(self, track_id: int, status: Status, from_frame: int, label: str) -> int:
        targets = [(f, i) for f in range(from_frame, self.num_frames)
                   for i, a in enumerate(self._boxes(f))
                   if a.box.track_id == track_id and a.status in NEEDS_REVIEW]
        with self._transaction(label, {f for f, _ in targets}, track_id=track_id,
                               from_frame=from_frame, count=len(targets)):
            for f, i in targets:
                self.frames[f][i] = self.frames[f][i].with_status(status)
        return len(targets)

    def accept_track(self, track_id: int, from_frame: int = 0) -> int:
        """Accept every still-pending box of this track from `from_frame` on. Returns how many."""
        return self._set_track(track_id, Status.ACCEPTED, from_frame, "accept_track")

    def reject_track(self, track_id: int, from_frame: int = 0) -> int:
        return self._set_track(track_id, Status.REJECTED, from_frame, "reject_track")

    def edit(self, frame: int, idx: int, **fields) -> None:
        """Change box fields (x, y, z, dx, dy, dz, heading, label). Raises ValueError if the
        result is not a valid box; the session is left untouched in that case."""
        unknown = set(fields) - set(EDITABLE_FIELDS)
        if unknown:
            raise ValueError(f"cannot edit {sorted(unknown)}")
        a = self._item(frame, idx)
        new_box = replace(a.box, **fields)  # validates in BoundingBox3D.__post_init__
        status = Status.MANUAL if a.status is Status.MANUAL else Status.EDITED
        with self._transaction("edit", [frame], refill_track=a.box.track_id, index=idx,
                               track_id=a.box.track_id, fields=sorted(fields)):
            self.frames[frame][idx] = Annotation(new_box, status, a.source)

    def add_manual(self, frame: int, box: BoundingBox3D, track_id: int | None = None) -> int:
        """Add a human-drawn box. Gets a fresh track id unless one is given. Returns its index."""
        tid = track_id if track_id is not None else (
            box.track_id if box.track_id is not None else self.new_track_id())
        self._next_track_id = max(self._next_track_id, tid + 1)
        new = Annotation(box.with_track_id(tid), Status.MANUAL)
        with self._transaction("add", [self._check(frame)], refill_track=tid, track_id=tid,
                               label_name=box.label):
            _put(self.frames[frame], new)
        return self._position(frame, new)

    def _position(self, frame: int, ann: Annotation) -> int:
        """Index of this very Annotation object among the frame's boxes."""
        return next(i for i, a in enumerate(self._boxes(frame)) if a is ann)

    # -------------------------------------------------------- hints (docs/adr/0041)
    def accept_hint(self, frame: int, hint: str, box: BoundingBox3D, score: float | None = None) -> dict:
        """Add the hint's box as a human box (status MANUAL, source "hint"). It joins an existing track
        when one fits (verification.hints.choose_track, section 4a), else it gets a new track id; the
        interpolation of that track is recomputed in the same undo step.
        Returns {"index", "track_id", "joined"}."""
        from tracking.tracker import DEFAULT_MAX_CENTER_DISTANCE
        from verification.hints import choose_track

        frame = self._check(frame)
        boxes = {f: self._boxes(f) for f in range(max(0, frame - self.max_gap),
                                                  min(self.num_frames, frame + self.max_gap + 1))}
        tid = choose_track(boxes, frame, box, self.max_gap, KEY_STATUSES, Status.REJECTED,
                           DEFAULT_MAX_CENTER_DISTANCE)
        joined = tid is not None
        if tid is None:
            tid = self.new_track_id()
        self._next_track_id = max(self._next_track_id, tid + 1)
        new = Annotation(box.with_track_id(tid), Status.MANUAL, "hint")
        with self._transaction("hint_accept", [frame], refill_track=tid, hint=hint, label_name=box.label,
                               score=score if score is not None else box.score, track_id=tid, joined=joined,
                               index=len(self._boxes(frame))):
            _put(self.frames[frame], new)
        return {"index": self._position(frame, new), "track_id": tid, "joined": joined}

    def dismiss_hint(self, frame: int, hint: str, **detail) -> None:
        """Hide a hint in this session: a DismissedHint record in the frame's list (undoable)."""
        frame = self._check(frame)
        if hint in self.dismissed_hints(frame):
            return
        with self._transaction("hint_dismiss", [frame], hint=hint, **detail):
            self.frames[frame].append(DismissedHint(hint))

    def copy_to_frame(self, frame: int, idx: int, target: int) -> int:
        """Copy a box (same track id) into another frame as a human box; returns the new index.
        Speeds up manual annotation of objects that barely move between frames."""
        a = self._item(frame, idx)
        tid = a.box.track_id
        if tid is not None and any(x.box.track_id == tid and x.status is not Status.REJECTED
                                   for x in self.annotations(target)):
            raise ValueError(f"track {tid} already has a box in frame {target}")
        return self.add_manual(target, a.box, track_id=tid)

    # -------------------------------------------------------------- undo / redo
    def _swap(self, source: list, destination: list, label: str) -> str | None:
        if not source:
            return None
        src, dst = ("undo", "redo") if source is self._undo else ("redo", "undo")
        name, saved = source.pop()
        current = {f: list(self.frames[f]) for f in saved}
        for f, anns in saved.items():
            self.frames[f] = list(anns)
        destination.append((name, current))
        del destination[:-UNDO_LIMIT]
        self.history_ops += [("pop", src), ("push", dst, (name, current))]
        self.dirty_frames.update(saved)
        self.revision += 1
        self.log(label, frame=min(saved) if len(saved) == 1 else None, undone=name)
        return name

    def undo(self) -> str | None:
        return self._swap(self._undo, self._redo, "undo")

    def redo(self) -> str | None:
        return self._swap(self._redo, self._undo, "redo")

    def history_steps(self, stack: str) -> list[tuple[str, dict[int, list[Annotation]]]]:
        """The steps of the "undo" or "redo" stack, oldest first (a copy: changing it changes nothing)."""
        return list({"undo": self._undo, "redo": self._redo}[stack])

    # ------------------------------------------------------------------ logging
    def log(self, action: str, frame: int | None = None, **detail) -> None:
        self.events.append(Event(self._clock(), action, frame, detail))

    def active_seconds(self, max_gap: float = 30.0) -> float:
        """Time spent working: sum of gaps between consecutive events, ignoring gaps longer than
        `max_gap` seconds (breaks, coffee)."""
        ts = [e.t for e in self.events]
        return sum(b - a for a, b in itertools.pairwise(ts) if b - a <= max_gap)

    # --------------------------------------------------------------------- I/O
    def to_dict(self, include_events: bool = True) -> dict:
        """The session document (file format v2). Without events for stores that keep the event
        log separately (append-only, e.g. the session_events table)."""
        data = {
            "version": SESSION_VERSION,
            "sequence": self.sequence, "mode": self.mode,
            "frame_offset": self.frame_offset, "num_frames": self.num_frames,
            "next_track_id": self._next_track_id,
            "revision": self.revision,
            "frames": {str(f): [a.to_dict() for a in anns] for f, anns in self.frames.items() if anns},
            "undo": [step_to_dict(step) for step in self._undo],
            "redo": [step_to_dict(step) for step in self._redo],
        }
        if self.detector is not None:
            data["detector"] = dict(self.detector)
        if self.model is not None:
            data["model"] = self.model
        if include_events:
            data["events"] = [asdict(e) for e in self.events]
        return data

    @classmethod
    def from_dict(cls, data: dict, clock: Callable[[], float] = time.time) -> AnnotationSession:
        """Inverse of `to_dict` (v1 and v2 documents); no event is logged."""
        if data.get("version") not in READABLE_VERSIONS:
            raise ValueError(f"unsupported session version {data.get('version')}")
        # files written before the "participant" field was dropped still have it; it is ignored
        s = cls(data["sequence"], data["num_frames"], data["mode"], data["frame_offset"], clock)
        s._next_track_id = data["next_track_id"]
        for f, anns in data["frames"].items():
            s.frames[int(f)] = [item_from_dict(a) for a in anns]
        s.events = [Event(**e) for e in data.get("events", [])]
        s.revision = int(data.get("revision", 0))
        s.detector = dict(data["detector"]) if data.get("detector") is not None else None
        s.model = data.get("model")
        s._undo = [_step_from_dict(d) for d in data.get("undo", [])][-UNDO_LIMIT:]
        s._redo = [_step_from_dict(d) for d in data.get("redo", [])][-UNDO_LIMIT:]
        return s

    def metadata(self) -> dict:
        """The document without frames, history and events (stores that keep those apart)."""
        out = {"version": SESSION_VERSION, "sequence": self.sequence, "mode": self.mode,
               "frame_offset": self.frame_offset, "num_frames": self.num_frames,
               "next_track_id": self._next_track_id}
        if self.detector is not None:
            out["detector"] = dict(self.detector)
        if self.model is not None:
            out["model"] = self.model
        return out

    @classmethod
    def from_parts(cls, meta: dict, frames: dict, undo: list[dict], redo: list[dict], revision: int,
                   clock: Callable[[], float] = time.time) -> AnnotationSession:
        """A session from its stored parts (PgSessionStore); `undo`/`redo` may be only the newest steps."""
        return cls.from_dict({**meta, "frames": {str(f): a for f, a in frames.items()}, "undo": undo, "redo": redo,
                              "revision": revision}, clock)

    def clear_changes(self) -> None:
        """Forget dirty_frames / history_ops (after the store has written them)."""
        self.dirty_frames = set()
        self.history_ops = []

    def save(self, path) -> None:
        atomic_write_text(Path(path), json.dumps(self.to_dict()))  # a crash while saving cannot corrupt the previous file

    @classmethod
    def load(cls, path, clock: Callable[[], float] = time.time) -> AnnotationSession:
        """Read a session file and log "session_resume" (someone opens the session again)."""
        s = cls.from_dict(json.loads(Path(path).read_text()), clock)
        s.log("session_resume")
        return s


def step_to_dict(step) -> dict:
    label, frames = step
    return {"label": label, "frames": {str(f): [a.to_dict() for a in anns] for f, anns in frames.items()}}


def _step_from_dict(d: dict):
    return d["label"], {int(f): [item_from_dict(a) for a in anns] for f, anns in d["frames"].items()}
