"""Detect + track a sequence and cache the result as JSON (with settings metadata, see
verification/cache.py).

    track_sequence(seq, indices, threshold, fov)   -> tracked boxes per frame
    save_results / load_results / parse_results    cache files: {start, stop, frames, meta}
"""
from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import numpy as np

from common.boxes import BoundingBox3D
from infra.blob import LocalBlobStore
from ingestion.sequence import SequenceLoader
from tracking.tracker import Tracker
from verification import cache


class Cancelled(Exception):
    """track_sequence stopped because should_stop() said so; nothing was produced."""


def track_sequence(seq: SequenceLoader, indices: range, threshold: float, fov: str = "auto", detector=None,
                   should_stop: Callable[[], bool] | None = None,
                   progress: Callable[[float], None] | None = None,
                   model: str | None = None, hint_min_score: float | None = None,
                   hints_out: list | None = None) -> list[list[BoundingBox3D]]:
    """Detect + track `indices` of `seq`. `detector`: an already loaded detector (a worker's), else
    one of registry model `model` (None: the default) is made for this run. `should_stop` is asked
    before every frame (cooperative cancellation: raises Cancelled, the partial result is dropped);
    `progress(fraction)` is called after every frame.

    With `hint_min_score` (docs/adr/0041) the network runs once with its threshold at that score
    (the detector passed in must be made with it) and the detections are split: those >= `threshold`
    go to the tracker (the proposals), the hint candidates of the rest (verification.hints) are
    appended to `hints_out`, one list per frame."""
    if detector is None:
        from detection.detector import (
            Detector,  # heavy import (torch + pcdet), only when needed
        )
        from detection.registry import get_registry

        entry = get_registry().get(model)
        low = threshold if hint_min_score is None else min(threshold, hint_min_score)
        detector = Detector(entry.config, entry.checkpoint, score_threshold=low, fov=fov)
    view = _view_of(seq, indices, fov) if hint_min_score is not None else None
    tracker = Tracker()
    results = []
    t0 = time.time()
    for n, i in enumerate(indices, 1):
        if should_stop is not None and should_stop():
            raise Cancelled(f"stopped after {n - 1} of {len(indices)} frames")
        dets = detector.predict(seq[i])
        tracked = tracker.update([d for d in dets if d.score >= threshold])
        results.append(tracked)
        if hint_min_score is not None:
            from verification.hints import hint_candidates

            hints_out.append(hint_candidates(dets, tracked, threshold, hint_min_score, view))
        if progress is not None:
            progress(n / len(indices))
        if n % 10 == 0 or n == len(indices):
            print(f"  {n}/{len(indices)} frames ({(time.time() - t0) / n:.2f} s/frame)")
    return results


def _view_of(seq, indices: range, fov: str):
    """The view mask of a run (the resolved crop of the sequence, docs/adr/0041)."""
    from detection.fov import sequence_mode
    from verification.hints import view_mask

    mode = sequence_mode(seq, fov)
    return view_mask(mode, seq[indices.start].calib if mode == "camera" else None)


def hints_for_tracked(seq: SequenceLoader, indices: range, tracked: list[list[BoundingBox3D]], threshold: float,
                      hint_min_score: float, fov: str, detector,
                      should_stop: Callable[[], bool] | None = None,
                      progress: Callable[[float], None] | None = None) -> list[list[BoundingBox3D]]:
    """Hints of a session whose proposals are cached (the hints-only job, docs/adr/0041): the network
    once at `hint_min_score`; the system is the cached tracker output `tracked` (one list per frame of
    `indices`), so the hints match the proposals the session shows. The new proposals are discarded."""
    from verification.hints import hint_candidates

    view = _view_of(seq, indices, fov)
    out = []
    for n, (i, system) in enumerate(zip(indices, tracked, strict=True), 1):
        if should_stop is not None and should_stop():
            raise Cancelled(f"stopped after {n - 1} of {len(indices)} frames")
        out.append(hint_candidates(detector.predict(seq[i]), system, threshold, hint_min_score, view))
        if progress is not None:
            progress(n / len(indices))
    return out


def current_meta(threshold: float, fov: str, split: str | None, model: str | None = None) -> dict:
    """Settings of track_sequence(): the detector of registry model `model` (None: the default
    files of detection.paths), `threshold`, resolved FOV crop (detection.fov.sequence_mode), default
    Tracker(); `split` = KITTI split or None for a folder."""
    if model is None:
        return cache.make_meta(threshold, cache.tracker_params(Tracker()), fov=fov, split=split)
    from detection.registry import get_registry

    entry = get_registry().get(model)
    meta = cache.make_meta(threshold, cache.tracker_params(Tracker()), entry.config, entry.checkpoint,
                           fov=fov, split=split)
    meta["model"] = entry.id               # for information; the hashes identify the model
    if entry.available():                  # the registry's files: identified by the recorded hashes,
        meta.update(detector_config_hash=entry.config_hash,     # the same on every machine (line
                    checkpoint_hash=entry.checkpoint_hash)      # endings of the config, docs/adr/0040)
    return meta


def save_results(path: Path, indices: range, results: list[list[BoundingBox3D]], meta: dict | None = None) -> None:
    data = {
        "start": indices.start, "stop": indices.stop,
        "frames": [[asdict(b) for b in boxes] for boxes in results],
    }
    if meta is not None:
        data["meta"] = meta
    LocalBlobStore(path.parent).put(path.name, json.dumps(data).encode("utf-8"))   # atomic


def write_results(blobs, key: str, indices: range, results: list[list[BoundingBox3D]], meta: dict | None) -> None:
    """save_results into a BlobStore (atomic put)."""
    data = {"start": indices.start, "stop": indices.stop, "frames": [[asdict(b) for b in boxes] for boxes in results]}
    if meta is not None:
        data["meta"] = meta
    blobs.put(key, json.dumps(data).encode("utf-8"))


def parse_results(data: dict):
    indices = range(data["start"], data["stop"])
    results = [[BoundingBox3D(**b) for b in boxes] for boxes in data["frames"]]
    return indices, results


def load_results(path: Path):
    return parse_results(json.loads(path.read_text()))


def print_stats(results: list[list[BoundingBox3D]]) -> None:
    lengths: Counter = Counter()
    labels: dict[int, str] = {}
    for boxes in results:
        for b in boxes:
            lengths[b.track_id] += 1
            labels[b.track_id] = b.label
    if not lengths:
        print("No tracks.")
        return
    per_class = Counter(labels.values())
    print(f"\nTracks: {len(lengths)}  ({dict(per_class)})")
    print(f"Mean track length: {np.mean(list(lengths.values())):.1f} frames, "
          f"longest: {max(lengths.values())}, single-frame tracks: "
          f"{sum(1 for v in lengths.values() if v == 1)}")
