"""E8 smoothing (ADR 0036): recording tracker, RTS, constant size."""
from __future__ import annotations

import math

import numpy as np
import pytest

from common.boxes import BoundingBox3D
from experiments.lib.smoothing import (
    RecordingTracker,
    rts_smooth,
    smooth_tracks,
    track_frames,
)
from tracking.tracker import Tracker


def car(x, y, heading=0.0, dx=4.0, score=0.9):
    return BoundingBox3D(x, y, -0.8, dx, 1.8, 1.6, heading, "Car", score)


def noisy_sequence(n=30, seed=0):
    rng = np.random.default_rng(seed)
    frames = []
    for k in range(n):
        f = [car(10 + 1.0 * k + rng.normal(0, 0.2), 2 + rng.normal(0, 0.2), dx=4.0 + rng.normal(0, 0.3))]
        if k % 7 != 3:          # second object with dropouts
            f.append(car(30 - 0.5 * k + rng.normal(0, 0.2), -5 + rng.normal(0, 0.2), heading=math.pi))
        frames.append(f)
    return frames


def test_recording_tracker_output_identical():
    dets = noisy_sequence()
    a, b = Tracker(min_hits=3, max_age=5), RecordingTracker(min_hits=3, max_age=5)
    for f in dets:
        assert a.update(f) == b.update(f)
    for k, m in enumerate(b.measurements):
        assert all(d in dets[k] for d in m.values())


def test_none_is_identity_and_boxes_are_kept():
    tracks, meas = track_frames(noisy_sequence(), 0.5, {"min_hits": 3, "max_age": 5})
    assert smooth_tracks(tracks, meas, "none") == tracks
    for v in ("rts", "median_size", "rts_median_size"):
        sm = smooth_tracks(tracks, meas, v)
        assert [[b.track_id for b in f] for f in sm] == [[b.track_id for b in f] for f in tracks]
    with pytest.raises(ValueError):
        smooth_tracks(tracks, meas, "spline")


def test_median_size_constant_per_track():
    tracks, meas = track_frames(noisy_sequence(), 0.5, {"min_hits": 3, "max_age": 5})
    sm = smooth_tracks(tracks, meas, "median_size")
    sizes = {}
    for f, g in zip(sm, tracks):
        for b, o in zip(f, g):
            sizes.setdefault(b.track_id, set()).add((b.dx, b.dy, b.dz))
            assert (b.x, b.y, b.heading) == (o.x, o.y, o.heading)
    assert all(len(s) == 1 for s in sizes.values())


def test_rts_reduces_noise_on_a_straight_line():
    rng = np.random.default_rng(1)
    frames = list(range(40))
    truth = np.array([[5 + 0.8 * k, 1 + 0.1 * k, -0.8, 0.2] for k in frames])
    z = truth + rng.normal(0, [0.3, 0.3, 0.05, 0.05], truth.shape)
    sm = rts_smooth(frames, z)
    assert np.abs(sm[:, :2] - truth[:, :2]).mean() < 0.7 * np.abs(z[:, :2] - truth[:, :2]).mean()


def test_rts_heading_across_pi_and_gaps():
    frames = [0, 1, 2, 5, 6, 7]                                  # gap of two frames
    h = [math.pi - 0.02, -math.pi + 0.01, math.pi - 0.01, -math.pi + 0.02, math.pi - 0.02, -math.pi + 0.01]
    z = np.array([[k, 0.0, 0.0, a] for k, a in zip(frames, h)])
    sm = rts_smooth(frames, z)
    for a in sm[:, 3]:
        assert -math.pi < a <= math.pi
        assert abs(abs(a) - math.pi) < 0.05                      # stays near +-pi, never jumps to 0
    assert np.allclose(sm[:, 0], frames, atol=0.3)
