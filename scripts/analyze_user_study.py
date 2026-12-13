"""Analysis of the user study (docs/adr/0042, section 6).

    python -m scripts.analyze_user_study dump --out <file>        # with the settings of the stack
    python -m scripts.analyze_user_study analyze --dump <file> [--sus docs/user_study/sus.csv]

`dump` reads everything of U1-U5 from the stack (accounts, registrations, sessions with their final
frames and event logs, export jobs, the hint entries of the fragments for the study model) into one
JSON file ("-": stdout). It needs only the application's packages, so it runs in the API container.
The file holds participant data: keep it outside the repository.

`analyze` needs the KITTI labels and calibration (data/raw) and writes
tables/user_study.csv/.tex, tables/user_study_ratio.csv/.tex and figures/user_study/time_ratio.pdf.
Per participant and task: active time (ADR 0013), actions by type, recall / precision at IoU 0.5
(BEV and 3D) and MOTA / IDS (3D IoU 0.3) of the export against GT over the whole fragment and over
the frames reached, hint outcomes, deviations, SUS (Brooke) and the predicted v2.1 ratio.
No significance tests.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

from scripts.setup_user_study import (
    ASSIGNMENTS_CSV,
    FRAGMENT_IDS,
    FRAGMENTS_JSON,
    PARTICIPANTS,
    STUDY_MODEL,
    StudyError,
    load_fragments,
    read_assignments,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DUMP_VERSION = 1
IOU = 0.5                    # recall / precision (BEV and 3D)
IGNORE_IOU = 0.3             # an export box overlapping a KITTI ignore region is not a false positive
MOT_IOU = 0.3                # MOTA / IDS: TrackingEvaluator's default, as all experiments
ACTIVE_GAP = 30.0            # AnnotationSession.active_seconds (ADR 0013)
ACTION_COLUMNS = ("frame_change", "accept", "reject", "accept_track", "reject_track", "add", "edit", "undo", "redo",
                  "hint_accept", "hint_dismiss", "hint_goto", "hints_toggle", "playback_start")
SUS_FIELDS = ("participant", "mode", *[f"q{i}" for i in range(1, 11)])
HINT_OUTCOMES = ("accepted", "dismissed", "covered", "ignored")
QUALITY = ("recall_bev", "precision_bev", "recall_3d", "precision_3d", "mota", "ids")


# ================================================================== dump (in the stack)
def _iso(v) -> str | None:
    return v.isoformat() if v is not None else None


def dump(model: str = STUDY_MODEL) -> dict:
    """Everything the analysis needs from the stack, as JSON-able data."""
    from sqlalchemy import select

    from infra.auth import UserStore
    from infra.db import (
        JobRow,
        SequenceRow,
        SessionEventRow,
        SessionFrameRow,
        SessionRow,
        make_engine,
    )
    from infra.settings import get_settings
    from ingestion.folder import folder_key, frame_files
    from pipeline.session_builder import results_blobs
    from scripts.setup_user_study import cache_status, opening_args, study_folders

    s = get_settings()
    if not s.database_url or s.data_root is None:
        raise StudyError("dump needs LAL_DATABASE_URL and LAL_DATA_ROOT (the settings of the stack)")
    folders = study_folders(s.data_root)
    fragments = {}
    for fid, folder in folders.items():
        _, hints_key = cache_status(opening_args(folder, model))
        hints = json.loads(results_blobs().get(hints_key)) if hints_key else None
        fragments[fid] = {"folder": str(folder), "folder_key": folder_key(folder),
                          "num_frames": len(frame_files(folder)), "hints_key": hints_key,
                          "hints": {"start": hints["start"], "frames": hints["frames"]} if hints else None}
    engine = make_engine(s.database_url)
    try:
        users = UserStore(engine)
        participants = {}
        for p in PARTICIPANTS:
            u = users.by_name(p)
            if u is not None:
                participants[p] = {"id": u.id, "role": u.role}
        ids = [v["id"] for v in participants.values()]
        with engine.connect() as c:
            seqs = c.execute(select(SequenceRow.id, SequenceRow.name, SequenceRow.location, SequenceRow.owner_id,
                                    SequenceRow.num_frames).where(SequenceRow.owner_id.in_(ids))
                             .order_by(SequenceRow.id)).all()
            rows = c.execute(select(SessionRow.key, SessionRow.owner_id, SessionRow.sequence_id, SessionRow.model,
                                    SessionRow.status, SessionRow.revision, SessionRow.document, SessionRow.created_at,
                                    SessionRow.updated_at).where(SessionRow.owner_id.in_(ids))
                             .order_by(SessionRow.key)).all()
            sessions = []
            for r in rows:
                frames = c.execute(select(SessionFrameRow.frame, SessionFrameRow.annotations)
                                   .where(SessionFrameRow.session_key == r.key)).all()
                events = c.execute(select(SessionEventRow.t, SessionEventRow.action, SessionEventRow.frame,
                                          SessionEventRow.detail).where(SessionEventRow.session_key == r.key)
                                   .order_by(SessionEventRow.id)).all()
                sessions.append({"key": r.key, "owner_id": r.owner_id, "sequence_id": r.sequence_id, "model": r.model,
                                 "status": r.status, "revision": r.revision, "document": r.document,
                                 "created_at": _iso(r.created_at), "updated_at": _iso(r.updated_at),
                                 "frames": {str(f): a for f, a in frames},
                                 "events": [{"t": t, "action": action, "frame": frame, "detail": detail or {}}
                                            for t, action, frame, detail in events]})   # (Row.t is reserved)
            keys = {x["key"] for x in sessions}
            jobs = c.execute(select(JobRow.id, JobRow.state, JobRow.payload, JobRow.result, JobRow.created_at,
                                    JobRow.finished_at)          # the session is named in the payload
                             .where(JobRow.kind == "export", JobRow.owner_id.in_(ids))
                             .order_by(JobRow.created_at, JobRow.id)).all()
    finally:
        engine.dispose()
    exports = [{"id": j.id, "state": j.state, "session_key": j.payload.get("session_key"),
                "format": j.payload.get("format"), "include_unreviewed": bool(j.payload.get("include_unreviewed")),
                "include_empty": bool(j.payload.get("include_empty")),
                "requested_revision": j.payload.get("revision"), "revision": (j.result or {}).get("revision"),
                "summary": (j.result or {}).get("summary"), "created_at": _iso(j.created_at),
                "finished_at": _iso(j.finished_at)} for j in jobs if j.payload.get("session_key") in keys]
    return {"version": DUMP_VERSION, "dumped_at": dt.datetime.now(dt.UTC).isoformat(), "model": model,
            "fragments": fragments, "participants": participants,
            "sequences": [{"id": q.id, "name": q.name, "location": q.location, "owner_id": q.owner_id,
                           "num_frames": q.num_frames} for q in seqs],
            "sessions": sessions, "exports": exports}


# ================================================================== measures (pure)
def sus_score(answers) -> float:
    """Brooke's SUS score 0-100 from the 10 answers 1-5 (odd items positive, even negative)."""
    a = [int(x) for x in answers]
    if len(a) != 10 or any(not 1 <= x <= 5 for x in a):
        raise ValueError(f"SUS needs 10 answers between 1 and 5, got {answers}")
    return 2.5 * sum((x - 1) if i % 2 == 0 else (5 - x) for i, x in enumerate(a))


def read_sus(path: Path | None) -> dict[tuple[str, str], float]:
    """{(participant, mode): score}; rows with empty answers (the template) are skipped."""
    if path is None or not path.exists():
        return {}
    out = {}
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            answers = [(r.get(f"q{i}") or "").strip() for i in range(1, 11)]
            if not any(answers):
                continue
            if not all(answers):
                raise StudyError(f"{path}: incomplete SUS answers for {r['participant']} {r['mode']}")
            key = (r["participant"].strip(), r["mode"].strip())
            if key in out:
                raise StudyError(f"{path}: two SUS rows for {key}")
            try:
                out[key] = sus_score(answers)
            except ValueError as exc:
                raise StudyError(f"{path}: {key}: {exc}") from None
    return out


def write_sus_template(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(SUS_FIELDS)
        for p in PARTICIPANTS:
            for mode in ("manual", "assisted"):
                w.writerow([p, mode] + [""] * 10)
    return path


def match_counts(gt, ignore, pred, iou_fn, iou: float = IOU, ignore_iou: float = IGNORE_IOU) -> tuple[int, int, int]:
    """(TP, FP, FN) of one frame: one-to-one, same class, greedy by IoU >= `iou`; an unmatched
    prediction overlapping an ignore region (IoU >= `ignore_iou`, any class) is not a false positive."""
    tp = fp = 0
    for cls in sorted({b.label for b in gt} | {b.label for b in pred}):
        g = [b for b in gt if b.label == cls]
        d = [b for b in pred if b.label == cls]
        pairs = sorted(((iou_fn(x, y), i, j) for i, x in enumerate(d) for j, y in enumerate(g)),
                       key=lambda t: (-t[0], t[1], t[2]))
        used_d, used_g = set(), set()
        for v, i, j in pairs:
            if v < iou:
                break
            if i not in used_d and j not in used_g:
                used_d.add(i)
                used_g.add(j)
        tp += len(used_d)
        for i, x in enumerate(d):
            if i not in used_d and not any(iou_fn(x, ig) >= ignore_iou for ig in ignore):
                fp += 1
    return tp, fp, len(gt) - tp


def quality(gt_frames, pred_frames) -> dict:
    """Recall / precision (BEV and 3D at IOU) and MOTA / IDS (TrackingEvaluator at MOT_IOU) over the
    frames given; gt_frames[i] = (gt, ignore), pred_frames[i] = boxes with track ids. Precision is None
    without any counted prediction, everything None without GT."""
    from common.geometry import bev_iou, iou_3d
    from evaluation.tracking_metrics import TrackingEvaluator

    out: dict = {}
    for tag, fn in (("bev", bev_iou), ("3d", iou_3d)):
        tp = fp = fn_ = 0
        for (gt, ign), pred in zip(gt_frames, pred_frames):
            a, b, c = match_counts(gt, ign, pred, fn)
            tp, fp, fn_ = tp + a, fp + b, fn_ + c
        out[f"recall_{tag}"] = tp / (tp + fn_) if tp + fn_ else None
        out[f"precision_{tag}"] = tp / (tp + fp) if tp + fp else None
    ev = TrackingEvaluator(match_iou=MOT_IOU)
    for (gt, ign), pred in zip(gt_frames, pred_frames):
        ev.update(gt, ign, pred)
    s = ev.summary()
    out["mota"] = s["MOTA"] if s["gt_objects"] else None
    out["ids"] = s["id_switches"] if s["gt_objects"] else None
    out["gt_boxes"] = s["gt_objects"]
    return out


def frames_reached(session) -> int:
    """1 + the highest session frame with a human decision in the final state (a box accepted,
    edited, drawn or rejected, an accepted hint, a dismissed hint), 0 without any."""
    from verification.session import Status

    human = (Status.ACCEPTED, Status.EDITED, Status.MANUAL, Status.REJECTED)
    last = -1
    for f in range(session.num_frames):
        if any(a.status in human for a in session.annotations(f)) or session.dismissed_hints(f):
            last = f
    return last + 1


def classify_hints(session, hint_frames) -> list[dict]:
    """Every hint of the session's frames with its outcome at the end of the session (HINT_OUTCOMES):
    dismissed (a dismissed record), accepted (covered by a box of source "hint" that is not rejected),
    covered (hidden by another box) or ignored (still visible)."""
    from common.boxes import BoundingBox3D
    from verification.hints import covered, hint_id
    from verification.session import Status

    out = []
    for f in range(session.num_frames):
        hs = hint_frames[f] if f < len(hint_frames) else []
        boxes = session.annotations(f)
        from_hint = [a.box for a in boxes if a.source == "hint" and a.status is not Status.REJECTED]
        dismissed = session.dismissed_hints(f)
        for k, h in enumerate(hs):
            box = BoundingBox3D(**h["box"])
            hid = hint_id(f, k)
            if hid in dismissed:
                outcome = "dismissed"
            elif covered(box, from_hint):
                outcome = "accepted"
            elif covered(box, [a.box for a in boxes]):
                outcome = "covered"
            else:
                outcome = "ignored"
            out.append({"id": hid, "frame": f, "label": box.label, "score": h.get("score"), "outcome": outcome})
    return out


def exported_frames(session, include_unreviewed: bool, include_empty: bool) -> list[list]:
    """The boxes the export renders, per session frame (empty for frames it leaves out), with the
    session's track ids: export.formats.select_frames and final_boxes, as export_session uses them."""
    from export.formats import select_frames

    chosen = set(select_frames(session, include_unreviewed, include_empty)[0])
    return [session.final_boxes(f, include_pending=include_unreviewed) if f in chosen else []
            for f in range(session.num_frames)]


# ================================================================== analysis
def session_of(d: dict):
    from verification.session import AnnotationSession, Event

    s = AnnotationSession.from_parts(d["document"], {int(f): a for f, a in d["frames"].items()}, [], [],
                                     d["revision"])
    s.events = [Event(e["t"], e["action"], e["frame"], e["detail"]) for e in d["events"]]
    return s


def fragment_gt(fragment: dict, kitti_root: Path):
    """[(gt, ignore)] of the fragment's frames (LiDAR frame) and the source calibration."""
    from evaluation.ground_truth import load_frame_gt
    from ingestion.calibration import Calibration
    from ingestion.loader import parse_tracking_labels

    seq = fragment["sequence"]
    calib = Calibration.from_file(kitti_root / "training" / "calib" / f"{seq}.txt")
    labels = parse_tracking_labels(kitti_root / "training" / "label_02" / f"{seq}.txt")
    return [load_frame_gt(labels.get(fragment["start"] + i, []), calib) for i in range(fragment["frames"])], calib


def _fragment_of_sequence(dump_data: dict) -> dict[int, str]:
    """sequence id -> fragment id, by the registered folder."""
    by_folder = {v["folder"]: k for k, v in dump_data["fragments"].items()}
    return {q["id"]: by_folder[q["location"]] for q in dump_data["sequences"] if q["location"] in by_folder}


def task_rows(dump_data: dict, fragments: dict, assignments: list[dict], sus: dict, kitti_root: Path) -> list[dict]:
    """One row per assignment (participant, task) with every measure."""
    from evaluation.ground_truth import filter_to_camera_fov

    model = dump_data["model"]
    frag_of_seq = _fragment_of_sequence(dump_data)
    gts = {fid: fragment_gt(fragments[fid], kitti_root) for fid in FRAGMENT_IDS[1:]}
    rows = []
    for a in assignments:
        p, mode, fid = a["participant"], a["mode"], a["fragment"]
        row = {"participant": p, "task": a["task"], "mode": mode, "fragment": fid,
               "model": a["model"] or "", "session": "", "deviation": ""}
        deviations = []
        user = dump_data["participants"].get(p)
        mine = [s for s in dump_data["sessions"]
                if user and s["owner_id"] == user["id"] and frag_of_seq.get(s["sequence_id"]) == fid]
        same_mode = [s for s in mine if s["document"].get("mode") == mode]
        other_mode = [s for s in mine if s["document"].get("mode") != mode]
        chosen = None
        if mode == "assisted":
            right = [s for s in same_mode if s["model"] == model]
            wrong = [s for s in same_mode if s["model"] != model]
            deviations += [f"assisted session with model {s['model']}" for s in wrong]
            chosen = right[0] if right else (max(wrong, key=lambda s: len(s["events"])) if wrong else None)
        else:
            chosen = same_mode[0] if same_mode else None
        deviations += [f"extra {s['document'].get('mode')} session of {fid}" for s in other_mode]
        if chosen is None:
            deviations.append("no task session")
            row["deviation"] = "; ".join(deviations)
            rows.append(row)
            continue
        s = session_of(chosen)
        events = chosen["events"]
        counts = Counter(e["action"] for e in events)
        exports = [e for e in dump_data["exports"] if e["session_key"] == chosen["key"] and e["state"] == "done"]
        last = exports[-1] if exports else None
        iu, ie = (last["include_unreviewed"], last["include_empty"]) if last else (False, False)
        gt_frames, calib = gts[fid]
        if s.num_frames != len(gt_frames):
            raise StudyError(f"{chosen['key']}: {s.num_frames} frames, fragment {fid} has {len(gt_frames)}")
        pred = [filter_to_camera_fov(b, calib) for b in exported_frames(s, iu, ie)]
        reached = frames_reached(s)
        whole = quality(gt_frames, pred)
        part = quality(gt_frames[:reached], pred[:reached]) if reached else dict.fromkeys(QUALITY)
        row.update({
            "session": chosen["key"], "session_model": chosen["model"] or "",
            "active_s": s.active_seconds(ACTIVE_GAP),
            "wall_s": events[-1]["t"] - events[0]["t"] if events else 0.0,
            "frames": s.num_frames, "frames_reached": reached, "gt_boxes": whole["gt_boxes"],
            "exported_frames": sum(1 for b in exported_frames(s, iu, ie) if b),   # default options if never exported
            "exported": bool(last), "export_include_unreviewed": iu, "export_include_empty": ie,
            "n_events": len(events), **{f"n_{k}": counts.get(k, 0) for k in ACTION_COLUMNS},
            "actions_json": json.dumps(dict(sorted(counts.items())), sort_keys=True),
            **{k: whole[k] for k in QUALITY}, **{f"{k}_reached": part[k] for k in QUALITY},
        })
        if not last:
            deviations.append("not exported")
        if mode == "assisted":
            hint_data = dump_data["fragments"][fid]["hints"]
            if hint_data is None:
                deviations.append("no hints entry")
                outcomes = []
            else:
                off = s.frame_offset - hint_data["start"]
                outcomes = classify_hints(s, hint_data["frames"][off: off + s.num_frames])
            c = Counter(h["outcome"] for h in outcomes)
            row.update({"hints_total": len(outcomes), **{f"hints_{k}": c.get(k, 0) for k in HINT_OUTCOMES}})
        row["sus"] = sus.get((p, mode))
        row["predicted_v21_ratio"] = fragments[fid]["predicted_v21_ratio"]
        row["deviation"] = "; ".join(deviations)
        rows.append(row)
    return rows


def _median(values):
    v = [x for x in values if isinstance(x, (int, float)) and not isinstance(x, bool)]
    return statistics.median(v) if v else None


NUMERIC = ("active_s", "wall_s", "frames_reached", "n_events", *[f"n_{k}" for k in ACTION_COLUMNS],
           *QUALITY, *[f"{k}_reached" for k in QUALITY], "hints_total", *[f"hints_{k}" for k in HINT_OUTCOMES],
           "sus")


def median_rows(rows: list[dict]) -> list[dict]:
    out = []
    for mode in ("manual", "assisted"):
        mine = [r for r in rows if r["mode"] == mode]
        m = {"participant": "median", "task": "", "mode": mode, "fragment": "", "model": "", "session": "",
             "deviation": ""}
        for k in NUMERIC:
            if any(k in r for r in mine):
                m[k] = _median([r.get(k) for r in mine])
        out.append(m)
    return out


def ratio_rows(rows: list[dict]) -> list[dict]:
    """Per participant: active time assisted / manual next to the predicted ratio of the assisted fragment."""
    out = []
    for p in PARTICIPANTS:
        man = next((r for r in rows if r["participant"] == p and r["mode"] == "manual"), None)
        ass = next((r for r in rows if r["participant"] == p and r["mode"] == "assisted"), None)
        if not man or not ass or not man.get("active_s") or ass.get("active_s") is None:
            continue
        out.append({"participant": p, "manual_fragment": man["fragment"], "assisted_fragment": ass["fragment"],
                    "manual_active_s": man["active_s"], "assisted_active_s": ass["active_s"],
                    "measured_ratio": ass["active_s"] / man["active_s"],
                    "predicted_v21_ratio": ass["predicted_v21_ratio"],
                    "deviation": "; ".join(x for x in (man["deviation"], ass["deviation"]) if x)})
    if out:
        out.append({"participant": "median", "manual_fragment": "", "assisted_fragment": "",
                    **{k: _median([r[k] for r in out]) for k in ("manual_active_s", "assisted_active_s",
                                                                 "measured_ratio", "predicted_v21_ratio")},
                    "deviation": ""})
    return out


# ------------------------------------------------------------------ outputs
def _cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def write_csv(path: Path, rows: list[dict]) -> Path:
    cols: list[str] = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            w.writerow([_cell(r.get(c)) for c in cols])
    return path


def _num(v, nd: int = 2) -> str:
    if v is None:
        return "--"
    return f"{v:.{nd}f}".replace(".", ",").replace("-", "−")


MODE_PL = {"manual": "ręczny", "assisted": "wspomagany"}


def latex_tasks(rows: list[dict]) -> str:
    lines = [r"% scripts/analyze_user_study.py; $^{*}$ = deviation (column deviation of tables/user_study.csv);",
             r"% Klatki = frames reached / frames; Podpowiedzi = hints accepted / dismissed",
             r"\begin{tabular}{llrrrrrrrr}", r"\toprule",
             (r"Uczestnik & Tryb / fragment & Czas [min] & Klatki & Czułość 3D & Precyzja 3D & MOTA & IDS & "
             r"Podpowiedzi (p/o) & SUS \\"), r"\midrule"]
    for r in rows:
        frag = f"{MODE_PL[r['mode']]} {r['fragment']}".strip()
        frames = f"{r['frames_reached']}/{r['frames']}" if r.get("frames") else _num(r.get("frames_reached"), 1)
        hints = (f"{r['hints_accepted']}/{r['hints_dismissed']}" if r.get("participant") != "median"
                 and "hints_accepted" in r else (f"{_num(r.get('hints_accepted'), 1)}/{_num(r.get('hints_dismissed'), 1)}"
                                                if r.get("hints_accepted") is not None else "--"))
        ids = _num(r.get("ids"), 0 if r.get("participant") != "median" else 1)
        name = "mediana" if r["participant"] == "median" else r["participant"]
        mark = r"$^{*}$" if r.get("deviation") else ""
        active = r.get("active_s")
        lines.append(f"{name}{mark} & {frag} & {_num(active / 60 if active is not None else None, 1)} & {frames} & "
                     f"{_num(r.get('recall_3d'))} & {_num(r.get('precision_3d'))} & {_num(r.get('mota'))} & {ids} & "
                     f"{hints} & {_num(r.get('sus'), 1)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def latex_ratio(rows: list[dict]) -> str:
    lines = [r"% scripts/analyze_user_study.py; active time assisted / manual; $^{*}$ = deviation",
             r"\begin{tabular}{lllrrrr}", r"\toprule",
             (r"Uczestnik & Ręczny & Wspomagany & Czas ręczny [min] & Czas wspomagany [min] & Stosunek & "
             r"Przewidywany v2.1 \\"), r"\midrule"]
    for r in rows:
        name = "mediana" if r["participant"] == "median" else r["participant"]
        mark = r"$^{*}$" if r.get("deviation") else ""
        lines.append(f"{name}{mark} & {r['manual_fragment']} & {r['assisted_fragment']} & "
                     f"{_num(r['manual_active_s'] / 60, 1)} & {_num(r['assisted_active_s'] / 60, 1)} & "
                     f"{_num(r['measured_ratio'])} & {_num(r['predicted_v21_ratio'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def figure_ratio(rows: list[dict], path: Path) -> Path:
    """Measured active-time ratio per participant and its median against the predicted v2.1 ratio."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from scripts.make_thesis_figures import INK, MUTED, WIDTH, apply_style, num

    apply_style()
    people = [r for r in rows if r["participant"] != "median"]
    med = next((r for r in rows if r["participant"] == "median"), None)
    labels = [r["participant"] for r in people] + (["mediana"] if med else [])
    fig, ax = plt.subplots(figsize=(WIDTH, 0.42 * WIDTH))
    measured, predicted = "#2a78d6", "#eb6834"
    for i, r in enumerate(people + ([med] if med else [])):
        is_med = r is med
        ax.plot([i - 0.28, i + 0.28], [r["predicted_v21_ratio"]] * 2, color=predicted, lw=2,
                label="przewidywany (v2.1)" if i == 0 else None, solid_capstyle="round")
        ax.plot(i, r["measured_ratio"], "D" if is_med else "o", color=INK if is_med else measured, ms=7 if is_med else 6,
                mec="white", mew=1.0, zorder=3,
                label=("zmierzony (mediana)" if is_med else ("zmierzony" if i == 0 else None)))
        ax.annotate(num(r["measured_ratio"]), (i, r["measured_ratio"]), textcoords="offset points", xytext=(9, -3),
                    fontsize=7.5, color=INK)
    ax.axhline(1.0, color=MUTED, lw=0.8, ls=(0, (3, 3)), zorder=1)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    top = max([1.1] + [r["measured_ratio"] for r in people] + [r["predicted_v21_ratio"] for r in people])
    ax.set_ylim(0, top * 1.15)
    ax.set_ylabel("czas wspomagany / ręczny")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: num(v, 1)))
    ax.legend(loc="upper left", ncols=3)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def analyze(dump_path: Path, sus_path: Path | None, kitti_root: Path, fragments_path: Path, assignments_path: Path,
            tables_dir: Path, figures_dir: Path) -> dict:
    dump_data = json.loads(dump_path.read_text(encoding="utf-8"))
    if dump_data.get("version") != DUMP_VERSION:
        raise StudyError(f"{dump_path}: dump version {dump_data.get('version')}, expected {DUMP_VERSION}")
    fragments = load_fragments(fragments_path)
    rows = task_rows(dump_data, fragments, read_assignments(assignments_path), read_sus(sus_path), kitti_root)
    rows = sorted(rows, key=lambda r: (r["mode"] != "manual", r["participant"]))
    table = rows + median_rows(rows)
    ratios = ratio_rows(rows)
    out = {"tasks_csv": write_csv(tables_dir / "user_study.csv", table),
           "ratio_csv": write_csv(tables_dir / "user_study_ratio.csv", ratios)}
    (tables_dir / "user_study.tex").write_text(latex_tasks(table), encoding="utf-8")
    (tables_dir / "user_study_ratio.tex").write_text(latex_ratio(ratios), encoding="utf-8")
    out["tasks_tex"], out["ratio_tex"] = tables_dir / "user_study.tex", tables_dir / "user_study_ratio.tex"
    if ratios:
        out["figure"] = figure_ratio(ratios, figures_dir / "time_ratio.pdf")
    out["rows"], out["ratios"] = table, ratios
    return out


# ------------------------------------------------------------------ CLI
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump", help="read the study data from the stack into a JSON file")
    d.add_argument("--out", required=True, help="file, or - for stdout")
    d.add_argument("--model", default=STUDY_MODEL)
    a = sub.add_parser("analyze", help="measures, tables and the figure from a dump")
    a.add_argument("--dump", type=Path, required=True)
    a.add_argument("--sus", type=Path, default=PROJECT_ROOT / "docs" / "user_study" / "sus.csv")
    a.add_argument("--kitti-root", type=Path, default=PROJECT_ROOT / "data" / "raw")
    a.add_argument("--fragments", type=Path, default=FRAGMENTS_JSON)
    a.add_argument("--assignments", type=Path, default=ASSIGNMENTS_CSV)
    a.add_argument("--tables-dir", type=Path, default=PROJECT_ROOT / "tables")
    a.add_argument("--figures-dir", type=Path, default=PROJECT_ROOT / "figures" / "user_study")
    t = sub.add_parser("sus-template", help="write the empty SUS CSV")
    t.add_argument("--out", type=Path, default=PROJECT_ROOT / "docs" / "user_study" / "sus_template.csv")
    args = p.parse_args(argv)
    try:
        if args.cmd == "dump":
            text = json.dumps(dump(args.model))
            if args.out == "-":
                sys.stdout.write(text + "\n")
            else:
                Path(args.out).write_text(text + "\n", encoding="utf-8")
                print(f"wrote {args.out}", file=sys.stderr)
        elif args.cmd == "analyze":
            out = analyze(args.dump, args.sus, args.kitti_root, args.fragments, args.assignments, args.tables_dir,
                          args.figures_dir)
            for k in ("tasks_csv", "tasks_tex", "ratio_csv", "ratio_tex", "figure"):
                if k in out:
                    print(f"wrote {out[k]}")
            if not args.sus.exists():
                print(f"note: {args.sus} does not exist: the SUS column is empty", file=sys.stderr)
        else:
            print(f"wrote {write_sus_template(args.out)}")
    except StudyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
