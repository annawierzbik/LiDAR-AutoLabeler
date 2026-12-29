"""Screenshots of the web app for the thesis (docs/screenshots/<label>/*.png), with Playwright + Chromium.

    LAL_SHOT_USER=admin LAL_SHOT_PASSWORD=... python -m scripts.capture_screenshots --label before --setup
    LAL_SHOT_USER=admin LAL_SHOT_PASSWORD=... python -m scripts.capture_screenshots --label after

Needs a running app (README, "Interfejs w przeglądarce"), an admin account and the KITTI tracking
training sequence 0012 below LAL_DATA_ROOT (`raw/training/velodyne/0012`). The sequence is registered
once and opened in assisted mode. `--setup` (first run only) moves to the frame of the first hint and
sets the first three boxes of the list to edited (moved 0.1 m), rejected and accepted and adds a manual box; later runs
open the same session, so before and after show the same state. Rejected boxes are shown.
The viewport is 1280 x 800 CSS px at device scale 2.5 (3200 px wide, ~500 dpi at 16 cm): a laptop screen,
so that 13-14 px text is still about 6.5 pt when the whole screenshot is printed 16 cm wide.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from playwright.sync_api import Page, expect, sync_playwright
from playwright.sync_api import TimeoutError as PlaywrightTimeout

ROOT = Path(__file__).resolve().parents[1]
SEQ = "0012"
SEQ_PATH = "raw/training/velodyne/0012"


def api(page: Page, method: str, path: str, body: dict | None = None):
    return page.evaluate(
        """async ([method, path, body]) => {
            const csrf = (document.cookie.match(/(?:^|;\\s*)lal_csrf=([^;]*)/) || [])[1] || '';
            const r = await fetch(path, { method, headers: { 'Content-Type': 'application/json', 'X-CSRF-Token':
                decodeURIComponent(csrf), 'X-Client-Id': sessionStorage.getItem('lal:client') || 'shots' },
                body: body ? JSON.stringify(body) : undefined });
            return { status: r.status, json: await r.json().catch(() => null) };
        }""", [method, path, body])


def press(page: Page, key: str, wait: float = 350) -> None:
    page.keyboard.press(key)
    page.wait_for_timeout(wait)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--label", required=True, help="subfolder of docs/screenshots, e.g. before / after")
    p.add_argument("--setup", action="store_true", help="first run: choose the frame and set the box states")
    p.add_argument("--base", default="http://127.0.0.1:8000")
    p.add_argument("--size", default="1280x800", help="viewport in CSS px")
    p.add_argument("--scale", type=float, default=2.5, help="device scale factor")
    args = p.parse_args()
    out = ROOT / "docs" / "screenshots" / args.label
    out.mkdir(parents=True, exist_ok=True)
    user, password = os.environ["LAL_SHOT_USER"], os.environ["LAL_SHOT_PASSWORD"]

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        ctx = browser.new_context(viewport=dict(zip(("width", "height"), map(int, args.size.split("x")))),
                                  device_scale_factor=args.scale)
        ctx.set_default_timeout(60000)
        page = ctx.new_page()
        page.on("pageerror", lambda e: print("page error:", e, flush=True))
        page.on("console", lambda m: m.type == "error" and print("console:", m.text, flush=True))
        page.goto(args.base + "/login")
        page.wait_for_timeout(300)
        page.screenshot(path=str(out / "login.png"))
        page.fill("#username", user)
        page.fill("#password", password)
        page.click("#login")
        page.wait_for_url(lambda url: not url.rstrip("/").endswith("/login"), timeout=15000)
        page.wait_for_selector("#seqs", state="attached")

        r = api(page, "GET", "/api/v1/sequences?limit=200")
        assert r["status"] == 200, (page.url, r)
        seqs = r["json"]["items"]
        if not any(s["name"] == SEQ for s in seqs):
            r = api(page, "POST", "/api/v1/sequences/register", {"path": SEQ_PATH, "name": SEQ})
            assert r["status"] == 201, r
            page.reload()
        page.wait_for_selector(f"button[aria-label='Open {SEQ}']")
        page.wait_for_timeout(500)
        page.screenshot(path=str(out / "home.png"))
        page.goto(args.base + "/admin")
        page.wait_for_timeout(1200)
        page.screenshot(path=str(out / "admin.png"))

        page.goto(args.base + "/")
        page.check("input[name=mode][value=assisted]")
        for attempt in range(40):                                    # the previous run's tab lock expires after ~2 min
            page.click(f"button[aria-label='Open {SEQ}']")
            try:
                page.wait_for_url("**/annotate?sid=*", timeout=15000)
                break
            except PlaywrightTimeout:
                print("open:", page.locator("#openMsg").inner_text()[:100], flush=True)
                page.wait_for_timeout(10000)
        else:
            raise SystemExit("could not open the session")
        expect(page.locator("#sub")).to_contain_text("Frame", timeout=30000)
        page.wait_for_timeout(1500)
        page.locator("#view canvas").first.click(position={"x": 5, "y": 5})   # keyboard focus on the page

        state_file = ROOT / "docs" / "screenshots" / "frame.txt"
        if args.setup:
            press(page, "g", 1500)                                   # first hint: a frame with a hint
            frame = int(page.locator("#sub").inner_text().split()[1]) - 1
            state_file.write_text(str(frame), encoding="utf-8")
            items = page.locator("#list .item")
            for i, key in ((0, "i"), (1, "r"), (2, "a")):            # edited (moved), rejected, accepted
                items.nth(i).click(); page.wait_for_timeout(300); press(page, key, 600)
            press(page, "b", 800)                                    # manual
        frame = int(state_file.read_text(encoding="utf-8"))
        cur = int(page.locator("#sub").inner_text().split()[1]) - 1
        for _ in range(abs(frame - cur)):
            press(page, "ArrowRight" if frame > cur else "ArrowLeft", 120)
        page.wait_for_timeout(1500)
        print("frame", frame, flush=True)
        if not page.locator("#rej").is_checked():
            page.locator("#rej").check()
        press(page, "Tab", 400)                                      # one box selected
        page.mouse.move(2, 2)
        page.wait_for_timeout(1200)
        print("shooting annotate", flush=True)
        page.screenshot(path=str(out / "annotate.png"))
        page.locator("#view").screenshot(path=str(out / "annotate_view.png"))
        press(page, "ArrowRight", 1500)                              # the next frame: proposals still to review
        press(page, "Tab", 400)
        page.mouse.move(2, 2)
        page.wait_for_timeout(1200)
        page.screenshot(path=str(out / "annotate_next.png"))
        page.click("#home")                                          # leave: frees the session lock
        page.wait_for_url(lambda url: "/annotate" not in url, timeout=15000)
        browser.close()
    print(f"screenshots: {out}")


if __name__ == "__main__":
    main()
