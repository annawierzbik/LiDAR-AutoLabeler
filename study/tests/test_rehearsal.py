"""Rehearsal of the user study (docs/adr/0042, section 7): the whole scenario of one participant on the
e2e stack (API process, Celery worker with fake detection, PostgreSQL, Redis, browser) with synthetic
fragments and a synthetic KITTI-format GT: the setup script, U1's session in the browser (S in both
modes, F1 manual, F2 assisted with a hint accepted and one dismissed, the exports), then the dump and
the analysis with an example SUS CSV, and the reset of U1.

    docker compose -f docker-compose.db.yml up -d
    pytest -m e2e study/tests/test_rehearsal.py
"""
from __future__ import annotations

import csv
import re
import subprocess
import sys

import pytest
from playwright.sync_api import expect
from sqlalchemy import text

from study.tests.user_study_data import write_study_kitti
from tests.e2e.conftest import PROJECT_ROOT

pytestmark = [pytest.mark.e2e, pytest.mark.postgres]

FRAMES = 6
MODEL = "fake_a"            # the study model of the e2e stack (tests/fake_models/registry.yaml)


def run(stack, *args: str) -> str:
    out = subprocess.run([sys.executable, *args], check=False, cwd=PROJECT_ROOT, env=stack.env, capture_output=True, text=True,
                         timeout=180)
    assert out.returncode == 0, f"{args} exited {out.returncode}:\n{out.stdout}\n{out.stderr}"
    return out.stdout


def press(page, *keys):
    for k in keys:
        page.keyboard.press(k)


def client_id(page) -> str:
    return page.evaluate("() => sessionStorage.getItem('lal:client')")


def state(page, stack, sid, frame=0) -> dict:
    r = page.request.get(f"{stack.url}/api/v1/tabs/{sid}/state?frame={frame}", headers={"X-Client-Id": client_id(page)})
    assert r.ok, r.text()
    return r.json()


def wait_until(check, timeout=10.0):
    """Poll `check()` until it passes: returns something other than False and raises nothing. It may
    raise AssertionError, or IndexError / KeyError while the server has not applied the action yet
    (e.g. a new box's index does not exist yet). A comparison that stays False fails after `timeout`."""
    import time

    deadline = time.time() + timeout
    while True:
        try:
            result = check()
            if result is not False:
                return result
        except (AssertionError, IndexError, KeyError, StopIteration):
            if time.time() > deadline:
                raise
        else:
            assert time.time() <= deadline, f"still False after {timeout} s"
        time.sleep(0.05)


def open_fragment(page, stack, name: str, mode: str) -> str:
    page.goto(stack.url + "/")
    page.check(f"input[name=mode][value={mode}]")
    if mode == "assisted":
        expect(page.locator(f"input[name=model][value={MODEL}]")).to_be_checked()   # preselected: the default model
    page.get_by_role("button", name=f"Open {name}", exact=True).click()
    page.wait_for_url(re.compile(r"/annotate\?sid="), timeout=20000)
    expect(page.locator("#sub")).to_have_text(re.compile(rf"^Frame 1 of {FRAMES}, {mode} mode"))
    return page.url.split("sid=")[1]


def export(page, expect_info: str) -> None:
    page.click("#exp summary")
    page.click("#expRun")
    expect(page.locator("#expInfo")).to_contain_text(expect_info, timeout=20000)
    with page.expect_download() as dl:
        page.click("#expGo")
    assert dl.value.suggested_filename.endswith("_lidar_labels.zip")


def test_rehearsal_of_one_participant(page, make_stack, tmp_path, console_errors):
    stack = make_stack()
    data = write_study_kitti(tmp_path, FRAMES)
    run(stack, "-m", "study.setup_user_study", "fragments", "--data-dir", str(stack.data_root),
        "--kitti-root", str(data["kitti_root"]), "--fragments", str(data["fragments"]))
    out = run(stack, "-m", "study.setup_user_study", "setup", "--model", MODEL, "--timeout", "120")
    passwords = dict(re.findall(r"^\s+(U\d)\s+password: (\S+)", out, re.MULTILINE))
    assert sorted(passwords) == ["U1", "U2", "U3", "U4", "U5"]
    caches = sorted(p.name for p in stack.results_dir.glob("*.json"))
    assert len(caches) == 6                                              # proposals + hints of S, F1, F2

    # ---- U1 in the browser
    page.goto(stack.url + "/login")
    page.fill("#username", "U1")
    page.fill("#password", passwords["U1"])
    page.click("#login")
    page.wait_for_url(stack.url + "/")
    for name in ("S (szkolenie)", "F1", "F2"):
        expect(page.get_by_role("button", name=f"Open {name}", exact=True)).to_be_visible()

    sid = open_fragment(page, stack, "S (szkolenie)", "manual")             # training, both modes
    press(page, "b")
    wait_until(lambda: [a["status"] for a in state(page, stack, sid)["annotations"]] == ["manual"])
    sid = open_fragment(page, stack, "S (szkolenie)", "assisted")
    expect(page.locator("#hintCount")).to_have_text("hints: 0 in frame, 2 in sequence")   # precomputed
    press(page, "Tab", "a")
    wait_until(lambda: state(page, stack, sid)["stats"]["accepted"] == 1)

    sid = open_fragment(page, stack, "F1", "manual")                        # task 1: manual F1
    press(page, "b")
    for f in range(2, FRAMES + 1):                                          # copy to the next frame and go there
        expect(page.locator("#list .item.sel")).to_contain_text("manual")  # the new box is selected
        press(page, "c")
        expect(page.locator("#sub")).to_have_text(re.compile(rf"^Frame {f} of {FRAMES},"))
    wait_until(lambda: len(state(page, stack, sid, FRAMES - 1)["annotations"]) == 1)
    export(page, f"{FRAMES} frames with {FRAMES} boxes")

    sid = open_fragment(page, stack, "F2", "assisted")                      # task 2: assisted F2
    press(page, "Tab", "t", "Tab", "t")                                     # accept both tracks
    wait_until(lambda: state(page, stack, sid)["stats"]["reviewed"] == FRAMES + 3)
    press(page, "g")                                                        # the hint of frame 3: accepted
    expect(page.locator("#sub")).to_have_text(re.compile(rf"^Frame 3 of {FRAMES},"))
    press(page, "a")
    wait_until(lambda: state(page, stack, sid, 2)["hint_counts"]["sequence"] == 1)
    press(page, "g")                                                        # the hint of frame 5: dismissed
    expect(page.locator("#sub")).to_have_text(re.compile(rf"^Frame 5 of {FRAMES},"))
    press(page, "r")
    wait_until(lambda: state(page, stack, sid, 4)["hint_counts"] == {"frame": 0, "sequence": 0})
    export(page, f"{FRAMES} frames with {FRAMES + 3 + 1} boxes")

    # ---- dump, analysis, reset
    dump = tmp_path / "dump.json"
    run(stack, "-m", "study.analyze_user_study", "dump", "--out", str(dump), "--model", MODEL)
    sus = tmp_path / "sus.csv"
    sus.write_text("participant,mode,q1,q2,q3,q4,q5,q6,q7,q8,q9,q10\n"
                   "U1,manual,3,3,3,3,3,3,3,3,3,3\nU1,assisted,4,2,4,2,4,2,4,2,4,2\n")
    assignments = tmp_path / "assignments.csv"
    from study.setup_user_study import write_assignments

    write_assignments(assignments, MODEL)
    tables, figures = tmp_path / "tables", tmp_path / "figures"
    run(stack, "-m", "study.analyze_user_study", "analyze", "--dump", str(dump), "--sus", str(sus),
        "--kitti-root", str(data["kitti_root"]), "--fragments", str(data["fragments"]),
        "--assignments", str(assignments), "--tables-dir", str(tables), "--figures-dir", str(figures))
    with (tables / "user_study.csv").open(newline="", encoding="utf-8") as f:
        rows = {(r["participant"], r["mode"]): r for r in csv.DictReader(f)}
    man, ass = rows[("U1", "manual")], rows[("U1", "assisted")]
    measures = ["session", "active_s", "wall_s", "frames_reached", "n_events", "recall_bev", "precision_bev",
                "recall_3d", "precision_3d", "mota", "ids", "recall_3d_reached", "precision_3d_reached",
                "mota_reached", "ids_reached", "sus", "predicted_v21_ratio"]
    hints = ["hints_total", "hints_accepted", "hints_dismissed", "hints_covered", "hints_ignored"]
    assert [k for k in measures if man[k] == ""] == []
    assert [k for k in measures + hints if ass[k] == ""] == []
    assert (man["deviation"], ass["deviation"]) == ("", "")
    assert (man["fragment"], ass["fragment"], ass["session_model"]) == ("F1", "F2", MODEL)
    assert (man["exported"], ass["exported"]) == ("true", "true")
    assert float(man["active_s"]) > 0 and float(ass["active_s"]) > 0
    assert int(man["n_add"]) == FRAMES and int(ass["n_accept_track"]) == 2
    assert (int(ass["n_hint_accept"]), int(ass["n_hint_dismiss"]), int(ass["n_hint_goto"])) == (1, 1, 2)
    # the fake tracks are the GT (study/tests/user_study_data.py): Car 6 + Pedestrian 3 found, Cyclist 1 of 3
    assert float(ass["recall_3d"]) == pytest.approx(10 / 12) and float(ass["precision_3d"]) == 1.0
    assert int(ass["ids"]) == 0 and float(ass["mota"]) == pytest.approx(1 - 2 / 12)
    assert (ass["hints_total"], ass["hints_accepted"], ass["hints_dismissed"]) == ("2", "1", "1")
    assert (float(man["sus"]), float(ass["sus"])) == (50.0, 75.0)
    with (tables / "user_study_ratio.csv").open(newline="", encoding="utf-8") as f:
        ratio = next(r for r in csv.DictReader(f) if r["participant"] == "U1")
    assert float(ratio["measured_ratio"]) == pytest.approx(float(ass["active_s"]) / float(man["active_s"]), rel=1e-4)
    for p in (tables / "user_study.tex", tables / "user_study_ratio.tex", figures / "time_ratio.pdf"):
        assert p.stat().st_size > 0

    page.goto(stack.url + "/")                                             # no annotation page open any more
    out = run(stack, "-m", "study.setup_user_study", "reset", "U1")
    assert out.startswith("U1: deleted 4 sessions")                       # S manual, S assisted, F1, F2
    with stack.pg_engine.connect() as c:
        uid = c.execute(text("SELECT id FROM users WHERE username = 'U1'")).scalar()
        assert c.execute(text("SELECT count(*) FROM sessions WHERE owner_id = :u"), {"u": uid}).scalar() == 0
        assert c.execute(text("SELECT count(*) FROM tabs WHERE user_id = :u"), {"u": uid}).scalar() == 0
        assert c.execute(text("SELECT count(*) FROM sequences WHERE owner_id = :u"), {"u": uid}).scalar() == 3
    assert sorted(p.name for p in stack.results_dir.glob("*.json")) == caches
