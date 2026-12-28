"""Prepare the user study (docs/adr/0042, section 5).

    python -m scripts.setup_user_study fragments --data-dir <dir>   # KITTI -> <dir>/user_study/<S|F1|F2>/
    python -m scripts.setup_user_study setup [--model pointpillars_clean] [--new-passwords]
    python -m scripts.setup_user_study assignments                  # docs/user_study/assignments.csv
    python -m scripts.setup_user_study reset U3                     # delete U3's sessions and tabs

`fragments` needs the KITTI tracking data (data/raw) and no database. `setup` and `reset` run with
the settings of the stack (LAL_DATABASE_URL, LAL_DATA_ROOT, the job queue, the blob stores): in the
API container of the study stack (docker-compose.study.yml) or next to a local stack. `setup` creates
the accounts U1-U5 (passwords printed once, never written to a file), registers the three fragment
folders for each participant, precomputes the detections and hints of the study model through the
job queue and checks that the cache entries an opening looks for exist. Every subcommand is
idempotent.
"""
from __future__ import annotations

import argparse
import csv
import json
import secrets
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STUDY_MODEL = "pointpillars_clean"
PARTICIPANTS = ("U1", "U2", "U3", "U4", "U5")
FRAGMENT_IDS = ("S", "F1", "F2")
SUBDIR = "user_study"                                  # below the data root
SEQUENCE_NAMES = {"S": "S (szkolenie)", "F1": "F1", "F2": "F2"}
# (mode, fragment) of task 1 and task 2 (section 1 of the ADR)
TASKS = {
    "U1": (("manual", "F1"), ("assisted", "F2")),
    "U2": (("assisted", "F1"), ("manual", "F2")),
    "U3": (("manual", "F2"), ("assisted", "F1")),
    "U4": (("assisted", "F2"), ("manual", "F1")),
    "U5": (("manual", "F1"), ("assisted", "F2")),
}
FRAGMENTS_JSON = PROJECT_ROOT / "docs" / "user_study" / "fragments.json"
ASSIGNMENTS_CSV = PROJECT_ROOT / "docs" / "user_study" / "assignments.csv"
ASSIGNMENT_FIELDS = ("participant", "task", "mode", "fragment", "model")
PASSWORD_ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"   # no 0/o, 1/l/i: read aloud and typed by hand
OPENING_KINDS = ("open_session", "open_session_detect", "open_session_hints", "open_session_manual")


class StudyError(Exception):
    """A failure whose message is shown as it is."""


# ------------------------------------------------------------------ assignments
def assignment_rows(model: str = STUDY_MODEL) -> list[dict]:
    """One row per participant and task; the model only for assisted tasks."""
    return [{"participant": p, "task": n, "mode": mode, "fragment": frag, "model": model if mode == "assisted" else ""}
            for p in PARTICIPANTS for n, (mode, frag) in enumerate(TASKS[p], 1)]


def write_assignments(path: Path = ASSIGNMENTS_CSV, model: str = STUDY_MODEL) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ASSIGNMENT_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(assignment_rows(model))
    return path


def read_assignments(path: Path = ASSIGNMENTS_CSV) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = [{**r, "task": int(r["task"])} for r in csv.DictReader(f)]
    for r in rows:
        if r["participant"] not in PARTICIPANTS or r["mode"] not in ("manual", "assisted") \
                or r["fragment"] not in FRAGMENT_IDS[1:]:
            raise StudyError(f"{path}: unexpected row {r}")
    return rows


# ------------------------------------------------------------------ fragments
def load_fragments(path: Path = FRAGMENTS_JSON) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {f["id"]: f for f in data["fragments"]}


def fragment_points(seq, calib, frame: int):
    """The points of KITTI frame `frame` (frame number = file name, ADR 0043) inside the camera FOV,
    as float32 x y z intensity."""
    import numpy as np

    ids = seq.frame_ids
    if frame not in ids:
        raise StudyError(f"KITTI {seq.sequence} has no scan of frame {frame}")
    p = seq[ids.index(frame)].points
    return np.ascontiguousarray(p[calib.in_image_fov(p[:, :3])][:, :4], dtype="<f4")


def write_fragments(data_dir: Path, fragments: dict, kitti_root: Path, model: str = STUDY_MODEL) -> list[str]:
    """Write <data_dir>/user_study/<id>/000000.bin ... and fragment.json; returns a line per fragment.
    An existing folder is checked frame by frame and kept; StudyError if it differs."""
    from ingestion.calibration import Calibration
    from ingestion.sequence import SequenceLoader

    out = []
    for fid in FRAGMENT_IDS:
        f = fragments[fid]
        folder = data_dir / SUBDIR / fid
        calib = Calibration.from_file(kitti_root / "training" / "calib" / f"{f['sequence']}.txt")
        seq = SequenceLoader(kitti_root, "training", f["sequence"])
        meta = {"id": fid, "sequence": f["sequence"], "start": f["start"], "frames": f["frames"], "model": model,
                "points": "KITTI velodyne cropped to the camera FOV (Calibration.in_image_fov)"}
        existing = sorted(folder.glob("*.bin")) if folder.is_dir() else []
        if existing and len(existing) != f["frames"]:
            raise StudyError(f"{folder} has {len(existing)} frames, the fragment {f['frames']}; move it away first")
        folder.mkdir(parents=True, exist_ok=True)
        same = 0
        for i in range(f["frames"]):
            data = fragment_points(seq, calib, f["start"] + i).tobytes()
            target = folder / f"{i:06d}.bin"
            if target.exists():
                if target.read_bytes() != data:
                    raise StudyError(f"{target} differs from KITTI {f['sequence']} frame {f['start'] + i}; "
                                     "move the folder away first")
                same += 1
            else:
                target.write_bytes(data)
        (folder / "fragment.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
        out.append(f"{fid}: {folder} = KITTI {f['sequence']} frames {f['start']}-{f['start'] + f['frames'] - 1}"
                   + (" (already there)" if same == f["frames"] else ""))
    return out


# ------------------------------------------------------------------ stack
def study_folders(data_root: Path) -> dict[str, Path]:
    """The resolved fragment folders below the data root (as the register API resolves them)."""
    from infra.sequence_store import resolve_registered
    from ingestion.folder import validate_folder

    out = {}
    for fid in FRAGMENT_IDS:
        try:
            folder = resolve_registered(f"{SUBDIR}/{fid}", data_root)
            validate_folder(folder)
        except (OSError, ValueError, PermissionError) as exc:
            raise StudyError(f"fragment {fid}: {exc} (write the fragments first: setup_user_study fragments)") from None
        out[fid] = folder
    return out


def new_password() -> str:
    return "".join(secrets.choice(PASSWORD_ALPHABET) for _ in range(10))


def ensure_accounts(users, new_passwords: bool = False) -> tuple[dict[str, int], dict[str, str]]:
    """({participant: user id}, {participant: password printed now})."""
    ids, passwords = {}, {}
    for p in PARTICIPANTS:
        u = users.by_name(p)
        if u is None:
            pw = new_password()
            u = users.create(p, pw, "annotator")
            passwords[p] = pw
        else:
            if u.role != "annotator":
                raise StudyError(f"user {p} exists with role {u.role}, not annotator")
            if new_passwords:
                pw = new_password()
                users.set_password(u.id, pw)
                passwords[p] = pw
        ids[p] = u.id
    return ids, passwords


def ensure_registrations(engine, ids: dict[str, int], folders: dict[str, Path]) -> dict[tuple[str, str], int]:
    """{(participant, fragment): sequence id}: each folder registered once per participant."""
    from sqlalchemy import select

    from infra.db import SequenceRow
    from infra.sequence_store import SequenceStore
    from ingestion.folder import frame_files

    store, out = SequenceStore(engine), {}
    for p, uid in ids.items():
        for fid, folder in folders.items():
            with engine.connect() as c:
                found = c.execute(select(SequenceRow.id).where(SequenceRow.owner_id == uid,
                                                               SequenceRow.source == "folder",
                                                               SequenceRow.location == str(folder))
                                  .order_by(SequenceRow.id)).scalars().first()
            if found is None:
                names = [f.name for f in frame_files(folder)]
                found = store.add(SEQUENCE_NAMES[fid], "folder", str(folder), {"folder": str(folder), "frames": names},
                                  len(names), uid)["id"]
            out[(p, fid)] = found
    return out


def opening_args(folder: Path, model: str):
    """Session-builder arguments of an assisted opening of a registered fragment folder."""
    from ingestion.folder import frame_files
    from pipeline.session_builder import make_args

    return make_args(folder=str(folder), frames=[f.name for f in frame_files(folder)], mode="assisted", model=model)


def cache_status(args) -> tuple[bool, str | None]:
    """(proposals cached, hints key or None) as an opening on the cpu queue judges them: with the
    model's recorded hashes (pipeline.session_builder.new_session / hints_lookup, recorded=True)."""
    from detection.fov import sequence_mode
    from pipeline import hints_cache
    from pipeline.detect_track import current_meta
    from pipeline.session_builder import (
        _find_cached,
        file_names,
        model_entry,
        open_sequence,
        results_blobs,
        threshold_of,
    )

    seq = open_sequence(args)
    _, name, legacy = file_names(args)
    entry = model_entry(args)
    meta = current_meta(threshold_of(args), sequence_mode(seq, args.fov), None, entry.id)
    meta.update(detector_config_hash=entry.config_hash, checkpoint_hash=entry.checkpoint_hash)
    want = range(len(seq))
    proposals = _find_cached(name, want, meta, args.use_cache_without_weights, legacy) is not None
    found = hints_cache.find(results_blobs(), name, want, hints_cache.hints_meta(meta, entry.hint_min_score))
    return proposals, (found[0] if found else None)


def wait_jobs(queue, jobs: dict[str, str], timeout: float, poll: float = 1.0) -> None:
    """Wait until every job is final; StudyError naming the jobs that failed or timed out."""
    from infra.jobs import FINAL

    deadline, left = time.time() + timeout, dict(jobs)
    while left:
        for fid, jid in list(left.items()):
            st = queue.status(jid)
            if st.state in FINAL:
                del left[fid]
                if st.state != "done":
                    raise StudyError(f"precomputing {fid}: job {jid} {st.state}: {st.message}")
                print(f"  {fid}: job {jid} done", flush=True)
        if left and time.time() > deadline:
            raise StudyError(f"precomputing timed out after {timeout:.0f} s: {left} (is a GPU worker running?)")
        if left:
            time.sleep(poll)


def precompute(queue, folders: dict[str, Path], model: str, hints_enabled: bool, timeout: float) -> dict[str, dict]:
    """Detections (and hints) of `model` for every fragment in the cache; returns the final status."""
    from infra.tasks import detect_track_payload

    jobs = {}
    for fid, folder in folders.items():
        args = opening_args(folder, model)
        proposals, hints = cache_status(args)
        if not proposals:
            jobs[fid] = queue.submit("detect_track", detect_track_payload(args), title=f"user study {fid} ({model})")
        elif hints_enabled and hints is None:
            jobs[fid] = queue.submit("detect_hints", detect_track_payload(args), title=f"user study {fid} hints ({model})")
    if jobs:
        print(f"precomputing {', '.join(jobs)} with {model} ...", flush=True)
        wait_jobs(queue, jobs, timeout)
    out = {}
    for fid, folder in folders.items():
        proposals, hints = cache_status(opening_args(folder, model))
        if not proposals or (hints_enabled and hints is None):
            raise StudyError(f"fragment {fid}: after precomputing, proposals cached = {proposals}, hints = {hints}")
        out[fid] = {"proposals": proposals, "hints_key": hints, "computed_now": fid in jobs}
    return out


def setup(model: str = STUDY_MODEL, new_passwords: bool = False, timeout: float = 1800.0) -> int:
    from detection.registry import get_registry
    from infra.auth import UserStore
    from infra.db import make_engine
    from infra.settings import get_settings, make_task_queue

    s = get_settings()
    if not s.database_url or s.data_root is None:
        raise StudyError("setup needs LAL_DATABASE_URL and LAL_DATA_ROOT (the settings of the stack)")
    get_registry().get(model)                                    # UnknownModel for a wrong id
    if s.default_detector not in (None, model):
        print(f"warning: LAL_DEFAULT_DETECTOR is {s.default_detector}, not the study model {model}: the home page "
              "preselects another model (docker-compose.study.yml sets it)", file=sys.stderr)
    folders = study_folders(s.data_root)
    engine = make_engine(s.database_url)
    try:
        ids, passwords = ensure_accounts(UserStore(engine), new_passwords)
        seqs = ensure_registrations(engine, ids, folders)
        status = precompute(make_task_queue(s), folders, model, s.hints_enabled, timeout)
    finally:
        engine.dispose()
    print("\nfragments (study model " + model + "):")
    for fid in FRAGMENT_IDS:
        st = status[fid]
        print(f"  {fid}: {folders[fid]}  proposals cached, hints {st['hints_key'] or 'off'}"
              f"{' (computed now)' if st['computed_now'] else ''}")
    print("\naccounts (role annotator):")
    for p in PARTICIPANTS:
        shown = passwords.get(p, "(password unchanged)")
        tasks = ", ".join(f"{m} {f}" for m, f in TASKS[p])
        print(f"  {p}  password: {shown:<22} sequences {[seqs[(p, f)] for f in FRAGMENT_IDS]}  tasks: {tasks}")
    if passwords:
        print("\nThe passwords are shown only now; they are not stored anywhere else.")
    return 0


def reset(participant: str) -> list[str]:
    """Delete the participant's sessions (frames, history, events cascade) and tabs; returns the
    deleted session keys. Accounts, registrations and caches stay."""
    from sqlalchemy import delete, select

    from infra.auth import UserStore
    from infra.db import JobRow, SessionRow, TabRow, make_engine
    from infra.settings import get_settings

    if participant not in PARTICIPANTS:
        raise StudyError(f"unknown participant {participant!r} (one of {', '.join(PARTICIPANTS)})")
    s = get_settings()
    if not s.database_url:
        raise StudyError("reset needs LAL_DATABASE_URL (the settings of the stack)")
    engine = make_engine(s.database_url)
    try:
        u = UserStore(engine).by_name(participant)
        if u is None:
            raise StudyError(f"there is no account {participant} (run setup first)")
        with engine.begin() as c:
            active = c.execute(select(JobRow.id).where(JobRow.owner_id == u.id, JobRow.kind.in_(OPENING_KINDS),
                                                       JobRow.state.in_(("queued", "running", "cancelling")))).all()
            if active:
                raise StudyError(f"{participant} has openings still running ({[r.id for r in active]}); wait or cancel")
            keys = c.execute(select(SessionRow.key).where(SessionRow.owner_id == u.id)
                             .order_by(SessionRow.key)).scalars().all()
            c.execute(delete(TabRow).where(TabRow.user_id == u.id))
            c.execute(delete(SessionRow).where(SessionRow.owner_id == u.id))
    finally:
        engine.dispose()
    return list(keys)


# ------------------------------------------------------------------ CLI
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fragments", help="write the fragment folders from KITTI")
    f.add_argument("--data-dir", type=Path, required=True, help="the data root of the stack (LAL_DATA_DIR)")
    f.add_argument("--kitti-root", type=Path, default=PROJECT_ROOT / "data" / "raw")
    f.add_argument("--fragments", type=Path, default=FRAGMENTS_JSON)
    s = sub.add_parser("setup", help="accounts, registrations, precomputed detections and hints")
    s.add_argument("--model", default=STUDY_MODEL)
    s.add_argument("--new-passwords", action="store_true", help="set new passwords for existing accounts")
    s.add_argument("--timeout", type=float, default=1800.0, help="seconds to wait for the precomputing jobs")
    a = sub.add_parser("assignments", help="write docs/user_study/assignments.csv")
    a.add_argument("--out", type=Path, default=ASSIGNMENTS_CSV)
    a.add_argument("--model", default=STUDY_MODEL)
    r = sub.add_parser("reset", help="delete a participant's sessions and tabs")
    r.add_argument("participant")
    args = p.parse_args(argv)
    try:
        if args.cmd == "fragments":
            for line in write_fragments(args.data_dir, load_fragments(args.fragments), args.kitti_root):
                print(line)
        elif args.cmd == "setup":
            return setup(args.model, args.new_passwords, args.timeout)
        elif args.cmd == "assignments":
            print(f"wrote {write_assignments(args.out, args.model)}")
        else:
            keys = reset(args.participant)
            print(f"{args.participant}: deleted {len(keys)} sessions" + "".join(f"\n  {k}" for k in keys))
    except StudyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
