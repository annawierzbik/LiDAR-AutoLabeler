"""The optimal-assignment copy of the CLEAR MOT evaluator (experiments/lib/hungarian_eval.py)."""
import hashlib
import inspect
import random

import pytest

from common.boxes import BoundingBox3D
from evaluation.tracking_metrics import TrackingEvaluator
from experiments.lib.hungarian_eval import (
    HungarianTrackingEvaluator,
    greedy_pairs,
    optimal_pairs,
)

# sha256[:16] of inspect.getsource(TrackingEvaluator.update) when the copy was made
SOURCE_HASH = "b85db2fe614e8c71"


def test_the_copy_is_of_the_current_evaluator():
    src = inspect.getsource(TrackingEvaluator.update)
    assert hashlib.sha256(src.encode()).hexdigest()[:16] == SOURCE_HASH, (
        "evaluation/tracking_metrics.py TrackingEvaluator.update changed: update the copy in "
        "experiments/lib/hungarian_eval.py and SOURCE_HASH")


def test_optimal_differs_from_greedy_where_greedy_blocks_a_second_match():
    # A-X 0.9 taken first by greedy leaves B without a partner; optimal takes A-Y + B-X (1.5 > 0.9)
    cands = [(0.9, 0, 0), (0.8, 0, 1), (0.6, 1, 0)]
    assert greedy_pairs(cands) == {(0, 0)}
    assert optimal_pairs(cands) == {(0, 1), (1, 0)}
    assert optimal_pairs([]) == set()
    assert greedy_pairs([(0.5, 0, 0)]) == optimal_pairs([(0.5, 0, 0)]) == {(0, 0)}


def _car(x, y, tid):
    return BoundingBox3D(x=x, y=y, z=-1.0, dx=4.0, dy=1.8, dz=1.5, heading=0.0, label="Car", track_id=tid)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_same_numbers_as_the_system_evaluator_when_the_choice_is_unique(seed):
    rng = random.Random(seed)
    a, b = TrackingEvaluator(), HungarianTrackingEvaluator()
    for t in range(40):
        gt = [_car(10.0 * k + 0.05 * t, 0.0, k) for k in range(4) if rng.random() > 0.1]   # 10 m apart
        tracks = [_car(g.x + rng.gauss(0, 0.3), rng.gauss(0, 0.2), 100 + g.track_id + (t > 20) * (g.track_id == 2))
                  for g in gt if rng.random() > 0.15]
        if rng.random() < 0.3:
            tracks.append(_car(55.0, 5.0, 999))
        a.update(gt, [], tracks)
        b.update(gt, [], tracks)
    sa, sb = a.summary(), b.summary()
    assert sb.pop("frames_assignment_differs") == 0
    assert sa.keys() == sb.keys()
    for k in sa:
        assert sa[k] == pytest.approx(sb[k], abs=1e-12), k
