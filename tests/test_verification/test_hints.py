"""Hints for missed objects (docs/adr/0041): the candidate filter, the session (source, dismissed hints,
accepting with joining a track, undo / redo) and what hints never touch (stats, pending, export)."""
import numpy as np
import pytest

from common.boxes import BoundingBox3D
from verification.hints import (
    choose_track,
    hint_candidates,
    next_hint,
    view_mask,
    visible_hints,
)
from verification.session import KEY_STATUSES, AnnotationSession, DismissedHint, Status


def box(x, y=0.0, label="Car", score=0.9, tid=None, dx=4.0, dy=1.8):
    return BoundingBox3D(x, y, -1.0, dx, dy, 1.5, 0.0, label, score, tid)


def sq(x, score):
    """A 1 x 1 m footprint: two of them shifted by d along x have BEV IoU (1 - d) / (1 + d)."""
    return BoundingBox3D(x, 0.0, -1.0, 1.0, 1.0, 1.5, 0.0, "Pedestrian", score)


# ------------------------------------------------------------------ candidate filter
def test_the_score_band_is_min_score_inclusive_threshold_exclusive():
    dets = [box(5, 10 * i, score=s) for i, s in enumerate((0.39, 0.4, 0.59, 0.6, 0.9))]
    assert [d.score for d in hint_candidates(dets, [], 0.6, 0.4)] == [0.59, 0.4]      # by descending score


def test_overlap_with_the_tracker_output_limit_0_1():
    system = [sq(10.0, 0.9)]
    over = sq(10.8, 0.5)              # IoU 0.2 / 1.8 = 0.111 > 0.1: the system covers it
    under = sq(10.83, 0.45)           # IoU 0.17 / 1.83 = 0.093 <= 0.1: a hint
    assert hint_candidates([over, under], system, 0.6, 0.4) == [under]


def test_the_view_filter_on_the_hint_and_on_the_system():
    mask = view_mask("azimuth:39.75")
    front, behind = box(20, 2, score=0.5), box(-20, 2, score=0.5)
    assert hint_candidates([front, behind], [], 0.6, 0.4, mask) == [front]
    # a system box outside the view is not part of the system (E10 crops the tracker output too)
    assert view_mask("none") is None
    with pytest.raises(ValueError, match="calibration"):
        view_mask("camera", None)


def test_the_same_hints_as_e10_candidate_a():
    """The application's filter equals E10 source A (candidate_a, then s >= s_min) on random frames."""
    from experiments.run_e10_hints import candidate_a

    rng = np.random.default_rng(3)
    mask = view_mask("azimuth:39.75")
    for _ in range(30):
        dets = [box(*rng.uniform(-30, 30, 2), label=str(rng.choice(["Car", "Pedestrian", "Cyclist"])),
                    score=float(rng.uniform(0.1, 1.0)), dx=float(rng.uniform(0.5, 4)), dy=float(rng.uniform(0.5, 2)))
                for _ in range(25)]
        system = [d for d in dets if d.score >= 0.6][:6]
        e10 = [h.box for h in candidate_a(dets, system, 0.6, mask, 0.1) if h.score >= 0.4]
        ours = hint_candidates(dets, system, 0.6, 0.4, mask)
        assert sorted(map(id, ours)) == sorted(map(id, e10))


# ------------------------------------------------------------------ visibility, next hint
def test_visible_unless_dismissed_or_covered_by_any_box():
    hints = [box(20, 5, score=0.5), box(30, -5, score=0.45)]
    assert [h for h, _ in visible_hints(2, hints, [], set())] == ["2:0", "2:1"]
    assert [h for h, _ in visible_hints(2, hints, [box(20.2, 5)], set())] == ["2:1"]
    assert [h for h, _ in visible_hints(2, hints, [], {"2:1"})] == ["2:0"]


def test_next_hint_wraps_around():
    vis = {1: ["1:0", "1:1"], 4: ["4:0"]}
    assert next_hint(vis, 0, None) == (1, "1:0")
    assert next_hint(vis, 1, "1:0") == (1, "1:1")
    assert next_hint(vis, 1, "1:1") == (4, "4:0")
    assert next_hint(vis, 4, "4:0") == (1, "1:0")             # wraps
    assert next_hint(vis, 5, None) == (1, "1:0")
    assert next_hint(vis, 1, "1:5") == (4, "4:0")             # the current one is gone
    assert next_hint({}, 0, None) is None


# ------------------------------------------------------------------ the session
def session(n=10, tracks=()):
    """tracks: (track id, label, {frame: x})"""
    frames = [[] for _ in range(n)]
    for tid, label, xs in tracks:
        for f, x in xs.items():
            frames[f].append(box(x, label=label, tid=tid))
    return AnnotationSession.from_tracking("0000", frames)


def test_source_round_trip_and_old_sessions():
    s = session(3, [(0, "Car", {0: 10})])
    d = s.to_dict()
    assert "source" not in d["frames"]["0"][0]                              # system box: the default, not stored
    s.accept_hint(2, "2:0", box(30, 5, score=0.5))
    d = s.to_dict()
    assert d["frames"]["2"][0]["source"] == "hint"
    back = AnnotationSession.from_dict(d)
    a = back.annotations(2)[0]
    assert (a.status, a.source, a.origin) == (Status.MANUAL, "hint", "hint")
    assert back.annotations(0)[0].origin == "system"
    back.edit(2, 0, x=31.0)                                                 # an edit keeps the origin
    assert back.annotations(2)[0].source == "hint"


def test_a_dismissed_hint_is_a_record_that_no_box_reader_sees():
    s = session(3, [(0, "Car", {0: 10, 1: 11})])
    s.accept(0, 0)
    s.accept(1, 0)
    stats = s.stats()
    s.dismiss_hint(1, "1:0", label_name="Car", score=0.5)
    assert s.dismissed_hints(1) == {"1:0"}
    assert [type(x) for x in s.frames[1]] != [type(a) for a in s.annotations(1)]   # the record is in the frame
    assert len(s.annotations(1)) == 1 and s.stats() == stats
    assert not s.frame_has_pending(1) and s.next_pending_frame(0) is None
    assert s.final_boxes(1) == [s.annotations(1)[0].box]
    d = s.to_dict()
    assert {"dismissed_hint": "1:0"} in d["frames"]["1"]
    assert AnnotationSession.from_dict(d).dismissed_hints(1) == {"1:0"}
    assert s.undo() == "hint_dismiss" and s.dismissed_hints(1) == set()
    assert s.redo() == "hint_dismiss" and s.dismissed_hints(1) == {"1:0"}
    # boxes added after the record keep their index = position among the boxes
    i = s.add_manual(1, box(40))
    assert i == 1 and s.annotations(1)[1].box.x == 40 and isinstance(s.frames[1][-1], DismissedHint)
    assert [e.action for e in s.events if e.action.startswith("hint")] == ["hint_dismiss"]


def test_nothing_about_hints_in_the_export_and_the_frame_is_reviewed(tmp_path):
    from export import export_session

    s = session(2, [(0, "Car", {0: 10, 1: 10})])
    s.accept_track(0)
    s.dismiss_hint(0, "0:0")
    s.accept_hint(1, "1:0", box(30, 5, score=0.5))
    assert not any(s.frame_has_pending(f) for f in range(2))
    res = export_session(s, None, "lidar")
    assert res.summary.frames == 2 and res.summary.boxes == 3
    text = "".join(v.decode() if isinstance(v, bytes) else v for v in res.files.values())
    assert "dismissed" not in text and "hint" not in text


# ------------------------------------------------------------- joining a track (4a)
def test_an_accepted_hint_joins_a_system_track_and_the_hole_is_interpolated():
    s = session(10, [(0, "Car", {0: 10.0, 1: 10.5})])
    r = s.accept_hint(4, "4:0", box(11.8, score=0.5))       # |4 - 1| = 3 = MAX_GAP; 1.3 m <= 2.0 m (Car)
    assert r == {"index": 0, "track_id": 0, "joined": True}
    assert [a.status for f in (2, 3) for a in s.annotations(f)] == [Status.INTERPOLATED] * 2
    ev = s.events[-1]
    assert ev.action == "hint_accept" and ev.detail["joined"] is True and ev.detail["track_id"] == 0
    assert s.undo() == "hint_accept"
    assert all(not s.annotations(f) for f in range(2, 5))  # the box and its interpolated boxes
    assert s.redo() == "hint_accept"
    assert [len(s.annotations(f)) for f in (2, 3, 4)] == [1, 1, 1]


def test_consecutive_accepts_build_one_track():
    s = session(6)
    ids = [s.accept_hint(t, f"{t}:0", box(20 + 0.5 * t, score=0.5))["track_id"] for t in (1, 2, 3)]
    assert len(set(ids)) == 1
    assert [e.detail["joined"] for e in s.events if e.action == "hint_accept"] == [False, True, True]


@pytest.mark.parametrize("hint,why", [
    (box(11.0, label="Pedestrian", score=0.5), "other class"),
    (box(13.5, score=0.5), "center too far (2.5 m > 2.0 m)"),
])
def test_a_new_track_when_no_candidate_fits(hint, why):
    s = session(6, [(0, "Car", {1: 11.0})])
    assert s.accept_hint(2, "2:0", hint)["joined"] is False, why


def test_a_new_track_when_the_gap_is_too_long_or_the_track_is_in_the_frame():
    s = session(10, [(0, "Car", {0: 10.0})])
    assert s.accept_hint(4, "4:0", box(10.5, score=0.5))["joined"] is False          # |4 - 0| > MAX_GAP
    s = session(10, [(0, "Car", {0: 10.0, 2: 10.0})])                                 # frame 1 interpolated
    assert s.annotations(1)[0].status is Status.INTERPOLATED
    assert s.accept_hint(1, "1:0", box(10.5, score=0.5))["joined"] is False          # the track is in frame 1
    s = session(10, [(0, "Car", {0: 10.0, 1: 10.0})])
    s.reject(1, 0)                                                                    # a rejected box does not count
    assert s.accept_hint(1, "1:0", box(10.5, score=0.5))["track_id"] == 0


def test_the_nearest_center_wins_and_a_tie_goes_to_the_lower_track():
    s = session(6, [(0, "Car", {1: 10.0}), (1, "Car", {1: 12.0})])
    assert s.accept_hint(2, "2:0", box(11.6, score=0.5))["track_id"] == 1             # 0.4 m vs 1.6 m
    s = session(6, [(5, "Car", {1: 10.0}), (3, "Car", {1: 12.0})])
    assert s.accept_hint(2, "2:0", box(11.0, score=0.5))["track_id"] == 3             # 1.0 m each: lower id


def test_the_nearest_frame_decides_the_box_that_is_gated():
    """The track's box in the nearest frame with a key box is the one compared (class and center)."""
    s = session(3, [(0, "Car", {0: 30.0, 1: 10.0})])
    frames = {f: s.annotations(f) for f in range(3)}
    from tracking.tracker import DEFAULT_MAX_CENTER_DISTANCE

    assert choose_track(frames, 2, box(10.5), 3, KEY_STATUSES, Status.REJECTED, DEFAULT_MAX_CENTER_DISTANCE) == 0
    s = session(3, [(0, "Car", {0: 10.0, 1: 30.0})])
    frames = {f: s.annotations(f) for f in range(3)}
    assert choose_track(frames, 2, box(10.5), 3, KEY_STATUSES, Status.REJECTED, DEFAULT_MAX_CENTER_DISTANCE) is None
