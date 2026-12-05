"""Tracker options for the E2 ablations: association measure, size EMA, motion model."""
import numpy as np
import pytest

from common.boxes import BoundingBox3D
from tracking.tracker import DIM_ALPHA, Tracker


def box(x, y=0.0, z=-1.0, label="Car", dx=4.0, dy=1.8, dz=1.5, score=0.9):
    return BoundingBox3D(x=x, y=y, z=z, dx=dx, dy=dy, dz=dz, heading=0.0, label=label, score=score)


def ped(x, y=0.0):
    return box(x, y, label="Pedestrian", dx=0.6, dy=0.6, dz=1.7)


def ids(tracker, frames):
    out = []
    for f in frames:
        out.append([b.track_id for b in tracker.update(f)])
    return out


def test_invalid_options_are_refused():
    with pytest.raises(ValueError):
        Tracker(association="giou")
    with pytest.raises(ValueError):
        Tracker(motion_model="ctra")


# ---------------------------------------------------------------- association
def test_bev_iou_ignores_a_height_offset_that_3d_iou_does_not():
    # same footprint, 1.6 m apart in z (no vertical overlap): 3D IoU 0, BEV IoU 1
    frames = [[box(10.0, z=-1.0)], [box(10.0, z=0.6)]]
    assert ids(Tracker(min_hits=1, association="bev_iou"), frames) == [[0], [0]]
    assert ids(Tracker(min_hits=1, association="iou_3d"), frames) == [[0], [1]]


def test_center_distance_links_small_objects_without_overlap():
    # a pedestrian (0.6 m wide) moving 0.8 m per frame: no overlap with the (still motionless)
    # prediction of the 2nd frame, but within the 1.0 m default distance for pedestrians
    frames = [[ped(5.0)], [ped(5.8)], [ped(6.6)]]
    assert ids(Tracker(min_hits=1, association="center_distance"), frames) == [[0], [0], [0]]
    assert ids(Tracker(min_hits=1, association="iou_3d"), frames)[1] == [1]


def test_center_distance_respects_the_class_limit_and_the_class():
    t = Tracker(min_hits=1, association="center_distance", max_center_distance={"Pedestrian": 0.5})
    assert ids(t, [[ped(5.0)], [ped(5.8)]]) == [[0], [1]]                 # 0.8 m > 0.5 m
    t = Tracker(min_hits=1, association="center_distance")
    assert ids(t, [[ped(5.0)], [box(5.1)]]) == [[0], [1]]                 # other class never matches
    t = Tracker(min_hits=1, association="center_distance", max_center_distance={"Car": 2.0})
    assert ids(t, [[ped(5.0)], [ped(5.1)]]) == [[0], [1]]                 # class without a limit


def test_center_distance_picks_the_globally_closest_pairs():
    t = Tracker(min_hits=1, association="center_distance", max_center_distance={"Car": 3.0})
    ids(t, [[box(0.0), box(3.5)]])                                          # tracks 0 at 0 m, 1 at 3.5 m
    out = t.update([box(1.6), box(3.3)])
    assert {round(b.x, 1): b.track_id for b in out}[3.3] == 1
    assert sorted(b.track_id for b in out) == [0, 1]


# ------------------------------------------------------------------- size EMA
def test_size_ema_on_smooths_and_off_takes_the_last_size():
    frames = [[box(10.0, dx=4.0)], [box(10.0, dx=5.0)]]
    smooth = Tracker(min_hits=1)
    smooth.update(frames[0])
    assert smooth.update(frames[1])[0].dx == pytest.approx((1 - DIM_ALPHA) * 4.0 + DIM_ALPHA * 5.0)
    raw = Tracker(min_hits=1, size_ema=False)
    raw.update(frames[0])
    assert raw.update(frames[1])[0].dx == pytest.approx(5.0)


# --------------------------------------------------------------- motion model
def test_static_model_does_not_move_the_prediction():
    t = Tracker(min_hits=1, motion_model="static")
    for x in (0.0, 1.0, 2.0, 3.0):
        t.update([box(x)])
    track = t.tracks[0]
    assert np.array_equal(track.kf.F, np.eye(7))
    before = track.kf.position
    assert np.allclose(track.predict().center, before)


def test_constant_velocity_bridges_a_gap_that_the_static_model_loses():
    # a car moving 2.5 m per frame, missed for one frame: after the gap it is 5 m from where it was
    # last seen (more than its length), but where constant velocity predicts it
    xs = [0.0, 2.5, 5.0, 7.5, 10.0, 12.5]
    frames = [[box(x)] for x in xs] + [[]] + [[box(17.5)]]
    cv = ids(Tracker(min_hits=1), frames)
    st = ids(Tracker(min_hits=1, motion_model="static"), frames)
    assert cv[-1] == [0]
    assert st[-1] != [0]
