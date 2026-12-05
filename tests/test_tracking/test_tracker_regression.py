"""The default Tracker (and the original parameters) must give exactly the output recorded before
the E2 options were added (commit ff87778): same boxes, same track ids, floats equal bit for bit.

data/tracker_regression.json: 60 frames of real detections (KITTI tracking 0001, clean_666, camera
crop, score >= 0.5) and 80 synthetic frames; the expected output is stored as a sha256 per frame.
"""
import hashlib
import json
from pathlib import Path

import pytest

from common.boxes import BoundingBox3D
from tracking.tracker import Tracker

DATA = json.loads((Path(__file__).parent / "data" / "tracker_regression.json").read_text(encoding="utf-8"))
FIELDS = ("x", "y", "z", "dx", "dy", "dz", "heading", "score")
CASES = [(seq, setting) for seq in DATA["sequences"] for setting in DATA["settings"]]


def frame_hash(boxes) -> str:
    s = ";".join(f"{b.label},{b.track_id}," + ",".join(float(getattr(b, f)).hex() for f in FIELDS) for b in boxes)
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def decode(d) -> BoundingBox3D:
    return BoundingBox3D(**dict(zip(FIELDS, d[2:], strict=True)), label=d[0])


@pytest.mark.parametrize("explicit_defaults", [False, True])
@pytest.mark.parametrize(("seq", "setting"), CASES)
def test_output_is_bit_identical_to_the_recorded_one(seq, setting, explicit_defaults):
    kwargs = dict(DATA["settings"][setting])
    if explicit_defaults:      # the new options spelled out with their defaults change nothing
        kwargs.update(association="iou_3d", size_ema=True, motion_model="constant_velocity")
    tracker = Tracker(**kwargs)
    case = DATA["sequences"][seq]
    for i, (frame, expected) in enumerate(zip(case["input"], case["expected"][setting], strict=True)):
        got = frame_hash(tracker.update([decode(d) for d in frame]))
        assert got == expected, f"{seq} / {setting}: first difference in frame {i}"


def test_the_fixture_has_real_work_in_it():
    for case in DATA["sequences"].values():
        assert len(case["input"]) >= 60 and sum(map(len, case["input"])) > 300
