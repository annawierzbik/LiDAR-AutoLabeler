"""The admin panel in the browser (docs/adr/0026), against the real stack like test_annotate_ui:
creating users, what a non-admin gets, deleting uploads (also through the 409 -> force path) and
cancelling a queued job."""
from __future__ import annotations

import io
import re
import time
import zipfile

import numpy as np
import pytest
from playwright.sync_api import expect

from tests.e2e.conftest import NUM_FRAMES, PASSWORD, login

pytestmark = [pytest.mark.e2e, pytest.mark.postgres]


def csrf(page) -> str:
    return next(c["value"] for c in page.context.cookies() if c["name"] == "lal_csrf")


def upload(page, stack, name: str) -> dict:
    """Upload a small zip as the user logged in on `page` (through the API, as the home page does)."""
    buf = io.BytesIO()
    rng = np.random.default_rng(len(name))
    with zipfile.ZipFile(buf, "w") as z:
        for i in range(NUM_FRAMES):
            z.writestr(f"{name}/{i:04d}.bin", rng.uniform(-30, 30, (300, 4)).astype("<f4").tobytes())
    r = page.request.post(f"{stack.url}/api/v1/sequences/upload?name={name}", data=buf.getvalue(),
                          headers={"X-CSRF-Token": csrf(page), "Content-Type": "application/zip"})
    assert r.ok, r.text()
    return r.json()


def open_tab(page, stack, seq_id: int) -> str:
    """Open a manual session (so the sequence has a session) and wait until it is built."""
    r = page.request.post(f"{stack.url}/api/v1/tabs", data={"sequence_id": seq_id, "mode": "manual"},
                          headers={"X-CSRF-Token": csrf(page), "X-Client-Id": "tab-e2e-admin"})
    assert r.ok, r.text()
    sid = r.json()["sid"]
    deadline = time.time() + 20
    while page.request.get(f"{stack.url}/api/v1/tabs/{sid}", headers={"X-Client-Id": "tab-e2e-admin"}).json()["status"] != "ready":
        assert time.time() < deadline
        time.sleep(0.2)
    return sid


def seq_row(page, name: str):
    return page.locator("#seqs tr", has=page.locator("td", has_text=re.compile(rf"^{re.escape(name)}$")))


def test_admin_creates_a_user_who_gets_no_admin_panel(page, browser, stack, console_errors):
    stack.user("boss", "admin")
    login(page, stack, "boss")
    expect(page.locator("#adminLink")).to_be_visible()
    page.click("#adminLink")
    page.wait_for_url(stack.url + "/admin")
    expect(page.locator("#users tr")).to_have_count(2)                       # anna and boss

    page.fill("#newName", "carol")
    page.fill("#newPassword", "short")
    page.click("#createUser")
    expect(page.locator("#userMsg")).to_have_class(re.compile(r"\berr\b"))
    expect(page.locator("#userMsg")).to_contain_text("password")             # the API's message: at least 8 characters
    console_errors.expect("422")
    page.fill("#newPassword", PASSWORD)
    page.fill("#newName", "anna")
    page.click("#createUser")
    expect(page.locator("#userMsg")).to_contain_text("already exists")
    console_errors.expect("409")
    page.fill("#newName", "carol")
    page.select_option("#newRole", "annotator")
    page.click("#createUser")
    expect(page.locator("#userMsg")).to_have_text("Created carol (annotator).")
    expect(page.locator("#users tr")).to_have_count(3)

    other = browser.new_context()
    try:
        carol = other.new_page()
        console_errors.guard(other)
        login(carol, stack, "carol")
        expect(carol.locator("#me")).to_have_text("carol (annotator)")
        expect(carol.locator("#adminLink")).to_be_hidden()
        carol.goto(stack.url + "/admin")
        expect(carol.locator("#denied")).to_have_text("This page is for administrators.")
        expect(carol.locator("#panel")).to_be_hidden()
        r = carol.request.get(stack.url + "/api/v1/users")                   # the data is refused, not only hidden
        assert r.status == 403 and r.json()["error"]["code"] == "forbidden"
    finally:
        other.close()


def test_admin_deletes_uploads_including_one_with_sessions(page, browser, stack, console_errors):
    other = browser.new_context()
    try:
        anna = other.new_page()
        console_errors.guard(other)
        login(anna, stack, "anna")
        upload(anna, stack, "free")
        busy = upload(anna, stack, "busy")
        open_tab(anna, stack, busy["id"])
    finally:
        other.close()

    stack.user("boss", "admin")
    login(page, stack, "boss")
    page.goto(stack.url + "/admin")
    expect(seq_row(page, "drive").locator("button")).to_have_count(0)        # a registered folder: no Delete
    expect(seq_row(page, "drive").locator("td").nth(2)).to_have_text("folder")
    expect(seq_row(page, "free").locator("td").nth(1)).to_have_text("anna")

    row = seq_row(page, "free")
    row.get_by_role("button", name="Delete").click()
    row.get_by_role("button", name="Keep").click()                           # changed my mind: nothing happens
    expect(seq_row(page, "free")).to_have_count(1)
    seq_row(page, "free").get_by_role("button", name="Delete").click()
    seq_row(page, "free").get_by_role("button", name="Yes, delete").click()
    expect(page.locator("#seqMsg")).to_have_text(f"Deleted free: {NUM_FRAMES} frames.")
    expect(seq_row(page, "free")).to_have_count(0)

    row = seq_row(page, "busy")
    row.get_by_role("button", name="Delete").click()
    row.get_by_role("button", name="Yes, delete").click()
    console_errors.expect("409")
    expect(page.locator("#seqMsg")).to_contain_text("has 1 session(s)")
    row.get_by_role("button", name="Delete with sessions").click()
    expect(row).to_contain_text("This cannot be undone.")
    row.get_by_role("button", name="Yes, delete everything").click()
    expect(page.locator("#seqMsg")).to_have_text(f"Deleted busy: {NUM_FRAMES} frames, 1 session(s).")
    expect(seq_row(page, "busy")).to_have_count(0)
    expect(seq_row(page, "drive")).to_have_count(1)


def test_admin_cancels_a_queued_job(page, stack, console_errors):
    from celery import Celery
    from sqlalchemy import select

    from infra.db import JobRow
    from infra.pg_jobs import PgJobStore
    from tests.e2e.conftest import REDIS_URL

    # the worker re-sends queued jobs once when it starts: wait until it has started (answers a
    # ping), then make a job that no worker takes (in the jobs table, never sent to the broker)
    control = Celery("e2e-ping", broker=REDIS_URL).control
    deadline = time.time() + 30
    while not control.ping(destination=["w1@e2e"], timeout=1):
        assert time.time() < deadline, "the e2e worker did not start"
    job, _ = PgJobStore(stack.pg_engine).create("detect_track", "gpu", {"owner_id": stack.anna, "stuck": 1},
                                                 "stuck", "e2e-stuck")
    stack.user("boss", "admin")
    login(page, stack, "boss")
    page.goto(stack.url + "/admin")
    row = page.locator(f'#jobs tr[data-id="{job}"]')
    expect(row.locator("td").nth(0)).to_have_text("detect_track")
    expect(row.locator("td").nth(1)).to_have_text("gpu")
    expect(row.locator("td").nth(2)).to_have_text("queued")
    expect(row.locator("td").nth(4)).to_have_text("anna")
    row.get_by_role("button", name="Cancel").click()
    expect(page.locator("#jobMsg")).to_contain_text("Cancel requested")
    expect(row.locator("td").nth(2)).to_have_text("cancelled")
    expect(row.get_by_role("button", name="Cancel")).to_have_count(0)
    with stack.pg_engine.connect() as c:
        assert c.execute(select(JobRow.state).where(JobRow.id == job)).scalar() == "cancelled"
