"""Measures of the user-study analysis (docs/adr/0042, section 6): SUS, the recall / precision
matcher, frames reached, the hint outcomes and the boxes of the export."""
from dataclasses import replace

import pytest

from common.boxes import BoundingBox3D
from study.analyze_user_study import (
    classify_hints,
    exported_frames,
    frames_reached,
    match_counts,
    quality,
    read_sus,
    sus_score,
    write_sus_template,
)
from study.setup_user_study import StudyError
from study.tests.user_study_data import CAR, CYCLIST, PEDESTRIAN, VAN
from verification.session import AnnotationSession


# ------------------------------------------------------------------ SUS
@pytest.mark.parametrize(("answers", "score"), [
    ([3] * 10, 50.0),
    ([5, 1] * 5, 100.0),
    ([1, 5] * 5, 0.0),
    ([4, 2, 4, 2, 4, 2, 4, 2, 4, 2], 75.0),
    ([5, 1, 5, 1, 5, 1, 5, 1, 5, 2], 97.5),
])
def test_sus_is_brookes_score(answers, score):
    assert sus_score(answers) == score


@pytest.mark.parametrize("answers", [[3] * 9, [3] * 11, [0] + [3] * 9, [6] + [3] * 9])
def test_sus_refuses_wrong_answers(answers):
    with pytest.raises(ValueError):
        sus_score(answers)


def test_sus_csv_skips_the_empty_template_rows(tmp_path):
    path = write_sus_template(tmp_path / "sus.csv")
    lines = path.read_text().splitlines()
    assert lines[0] == "participant,mode,q1,q2,q3,q4,q5,q6,q7,q8,q9,q10"
    assert len(lines) == 11                                               # 5 participants x 2 modes
    assert read_sus(path) == {}
    lines[1] = "U1,manual,4,2,4,2,4,2,4,2,4,2"
    path.write_text("\n".join(lines) + "\n")
    assert read_sus(path) == {("U1", "manual"): 75.0}
    assert read_sus(tmp_path / "missing.csv") == {}


def test_sus_csv_refuses_incomplete_and_duplicate_rows(tmp_path):
    path = tmp_path / "sus.csv"
    path.write_text("participant,mode,q1,q2,q3,q4,q5,q6,q7,q8,q9,q10\nU1,manual,4,2,4,2,4,2,4,2,4,\n")
    with pytest.raises(StudyError, match="incomplete"):
        read_sus(path)
    path.write_text("participant,mode,q1,q2,q3,q4,q5,q6,q7,q8,q9,q10\n"
                    "U1,manual,3,3,3,3,3,3,3,3,3,3\nU1,manual,3,3,3,3,3,3,3,3,3,3\n")
    with pytest.raises(StudyError, match="two SUS rows"):
        read_sus(path)


# ------------------------------------------------------------------ matcher
def test_matcher_is_one_to_one_greedy_per_class():
    from common.geometry import iou_3d

    g = [CAR, replace(CAR, x=14.0)]
    d = [replace(CAR, x=10.2), replace(CAR, x=10.4), replace(PEDESTRIAN)]
    tp, fp, fn = match_counts(g, [], d, iou_3d)
    assert (tp, fp, fn) == (1, 2, 1)       # one detection per GT box; the Pedestrian has no GT of its class


def test_matcher_class_must_agree_and_iou_must_reach_the_threshold():
    from common.geometry import bev_iou

    assert match_counts([CAR], [], [replace(CAR, label="Van")], bev_iou) == (0, 1, 1)
    assert match_counts([CAR], [], [replace(CAR, x=12.5)], bev_iou) == (0, 1, 1)   # IoU < 0.5
    assert match_counts([CAR], [], [replace(CAR, x=10.5)], bev_iou) == (1, 0, 0)


def test_a_box_over_an_ignore_region_is_not_a_false_positive():
    from common.geometry import iou_3d

    assert match_counts([CAR], [VAN], [CAR, replace(VAN, label="Car")], iou_3d) == (1, 0, 0)
    assert match_counts([CAR], [], [CAR, replace(VAN, label="Car")], iou_3d) == (1, 1, 0)


def test_quality_counts_frames_without_boxes_as_misses_and_mota_uses_track_ids():
    gt = [([CAR.with_track_id(1)], []), ([CAR.with_track_id(1)], []), ([CAR.with_track_id(1)], [])]
    pred = [[CAR.with_track_id(7)], [CAR.with_track_id(8)], []]          # an id switch, then a miss
    q = quality(gt, pred)
    assert q["recall_3d"] == pytest.approx(2 / 3) and q["precision_3d"] == 1.0
    assert q["recall_bev"] == pytest.approx(2 / 3) and q["precision_bev"] == 1.0
    assert q["ids"] == 1
    assert q["mota"] == pytest.approx(1 - (1 + 0 + 1) / 3)
    none = quality(gt, [[], [], []])
    assert none["recall_3d"] == 0.0 and none["precision_3d"] is None      # no prediction: precision undefined
    empty = quality([], [])
    assert empty["recall_3d"] is None and empty["mota"] is None


# ------------------------------------------------------------------ session helpers
def _assisted(frames=4) -> AnnotationSession:
    results = [[CAR.with_track_id(0)] + ([PEDESTRIAN.with_track_id(1)] if i < 2 else []) for i in range(frames)]
    return AnnotationSession.from_tracking("frag", results, "assisted")


def test_frames_reached_is_one_past_the_last_human_decision():
    s = _assisted()
    assert frames_reached(s) == 0                                         # only pending boxes
    s.accept(1, 0)
    assert frames_reached(s) == 2
    s.reject(1, 1)
    s.dismiss_hint(2, "2:0")
    assert frames_reached(s) == 3
    m = AnnotationSession("frag", 5, "manual")
    assert frames_reached(m) == 0
    m.add_manual(3, CAR)
    assert frames_reached(m) == 4


def test_hints_are_accepted_dismissed_covered_or_ignored():
    s = _assisted()
    far = replace(CYCLIST, x=30.0, y=-8.0)
    hints = [[{"id": "0:0", "box": vars(CYCLIST), "score": 0.5}],
             [{"id": "1:0", "box": vars(CYCLIST), "score": 0.5}, {"id": "1:1", "box": vars(far), "score": 0.45}],
             [{"id": "2:0", "box": vars(CYCLIST), "score": 0.5}],
             []]
    s.accept_hint(0, "0:0", CYCLIST, 0.5)
    s.dismiss_hint(1, "1:0")
    s.add_manual(2, replace(CYCLIST, label="Pedestrian"))                 # another box over the hint
    out = classify_hints(s, hints)
    assert [(h["id"], h["outcome"]) for h in out] == [
        ("0:0", "accepted"), ("1:0", "dismissed"), ("1:1", "ignored"), ("2:0", "covered")]
    s.reject(0, next(i for i, a in enumerate(s.annotations(0)) if a.source == "hint"))   # deleted later:
    assert classify_hints(s, hints)[0]["outcome"] == "ignored"            # a rejected human box is gone


def test_exported_frames_are_the_frames_and_boxes_of_the_export():
    from export import export_session

    s = _assisted()
    s.accept_track(0)
    s.accept_track(1)
    s.reject(3, 0)                                                        # frame 3: reviewed, no final box
    s.add_manual(2, CYCLIST)
    from types import SimpleNamespace

    loader = SimpleNamespace(frame_names=[f"{i:06d}" for i in range(4)], calib_path=None)
    for iu, ie in ((False, False), (False, True), (True, False)):
        boxes = exported_frames(s, iu, ie)
        files = export_session(s, loader, "lidar", iu, ie).files
        rendered = {n: len(t.splitlines()) for n, t in files.items() if n.startswith("labels/")}
        assert rendered == {f"labels/{i:06d}.txt": len(b) for i, b in enumerate(boxes) if b or (ie and i == 3)}
    assert [b.track_id for b in exported_frames(s, False, False)[2]] == [a.box.track_id for a in s.annotations(2)]


def test_pending_frames_are_left_out_like_the_export():
    s = _assisted()
    s.accept(0, 0)
    s.accept(0, 1)
    assert [len(b) for b in exported_frames(s, False, False)] == [2, 0, 0, 0]
    assert [len(b) for b in exported_frames(s, True, False)] == [2, 2, 1, 1]


def test_boxes_are_plain_boxes():
    assert isinstance(exported_frames(_assisted(), True, False)[0][0], BoundingBox3D)
