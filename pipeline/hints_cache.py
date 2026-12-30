"""The hints cache (docs/adr/0041): one entry next to the proposals of a detection run,
results/<name>[_f<a>-<b>]_hints[_c<key>].json = {start, stop, frames: [[{id, box, score}]], meta}.

`meta` = the proposals' metadata (model hashes, threshold, tracker, FOV, split) plus
`hints: {min_score, max_bev_iou_with_system, source}`; an entry is used only when all of it matches,
so hints are per model and per lower threshold. Entries are immutable (ids <frame>:<k> are stable).
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import OrderedDict
from dataclasses import asdict

from common.boxes import BoundingBox3D
from verification import cache
from verification.hints import MAX_BEV_IOU_WITH_SYSTEM, SOURCE, hint_id


def hints_spec(min_score: float) -> dict:
    return {"min_score": float(min_score), "max_bev_iou_with_system": MAX_BEV_IOU_WITH_SYSTEM, "source": SOURCE}


def hints_meta(meta: dict, min_score: float) -> dict:
    return {**meta, "hints": hints_spec(min_score)}


def key_name(name: str, indices: range, num_frames: int) -> str:
    whole = indices.start == 0 and indices.stop == num_frames
    return f"{name}_hints.json" if whole else f"{name}_f{indices.start}-{indices.stop}_hints.json"


def _is_hints_name(stem: str, name: str) -> bool:
    return re.fullmatch(rf"{re.escape(name)}(_f\d+-\d+)?_hints(_c[0-9a-f]{{8}})?", stem) is not None


def _same(stored: dict | None, current: dict) -> bool:
    return stored is not None and not cache.differences(stored, current) and stored.get("hints") == current["hints"]


def candidates(blobs, name: str) -> list[str]:
    return [k for k in blobs.list(f"{name}_") if "/" not in k and k.endswith(".json") and _is_hints_name(k[:-5], name)]


def find(blobs, name: str, want: range, meta: dict) -> tuple[str, list[list[dict]]] | None:
    """(key, hint frames of `want`) of an entry made with `meta` (hints_meta) that covers `want`, or None."""
    for key in candidates(blobs, name):
        try:
            data = json.loads(blobs.get(key))
        except (KeyError, ValueError):
            continue
        if data["start"] <= want.start and want.stop <= data["stop"] and _same(data.get("meta"), meta):
            off = want.start - data["start"]
            return key, data["frames"][off: off + len(want)]
    return None


def output_key(blobs, key: str, meta: dict) -> str:
    """`key`, unless an entry with other settings is there: then <stem>_c<key of the settings and the hints>."""
    try:
        stored = json.loads(blobs.get(key)).get("meta")
    except KeyError:
        return key
    except ValueError:
        stored = None
    if _same(stored, meta):
        return key
    data = json.dumps([cache.config_key(meta), meta["hints"]], sort_keys=True).encode()
    digest = hashlib.sha1(data, usedforsecurity=False).hexdigest()[:8]
    return f"{key[:-5]}_c{digest}.json"


def frames_to_json(indices: range, hints: list[list[BoundingBox3D]]) -> list[list[dict]]:
    return [[{"id": hint_id(f, k), "box": asdict(h), "score": float(h.score)} for k, h in enumerate(fr)]
            for f, fr in zip(indices, hints, strict=True)]


def write(blobs, name: str, indices: range, num_frames: int, hints: list[list[BoundingBox3D]], meta: dict) -> str:
    """Store the hints of `indices` (meta = hints_meta(...)); returns the key."""
    key = output_key(blobs, key_name(name, indices, num_frames), meta)
    blobs.put(key, json.dumps({"start": indices.start, "stop": indices.stop,
                               "frames": frames_to_json(indices, hints), "meta": meta}).encode("utf-8"))
    return key


_LOADED: OrderedDict[tuple, list[list[BoundingBox3D]]] = OrderedDict()
_LOADED_MAX = 16


def load(blobs, key: str, start: int, count: int) -> list[list[BoundingBox3D]]:
    """Hint boxes of `count` frames from sequence frame `start` (session frames 0..count-1), in id
    order; kept in memory per process (entries never change)."""
    ck = (getattr(blobs, "root", id(blobs)), key, start, count)
    if ck in _LOADED:
        _LOADED.move_to_end(ck)
        return _LOADED[ck]
    data = json.loads(blobs.get(key))
    off = start - data["start"]
    frames = [[BoundingBox3D(**h["box"]) for h in fr] for fr in data["frames"][off: off + count]]
    _LOADED[ck] = frames
    while len(_LOADED) > _LOADED_MAX:
        _LOADED.popitem(last=False)
    return frames
