"""The API docs page (docs/adr/0027) in the browser: vendored Swagger UI loads under the page's CSP
without console errors, and "Try it out" on a changing endpoint works because the page adds the
X-CSRF-Token header from the lal_csrf cookie (the API's CSRF check is unchanged)."""
from __future__ import annotations

import pytest
from playwright.sync_api import expect

from tests.e2e.conftest import login

pytestmark = [pytest.mark.e2e, pytest.mark.postgres]


def operation(page, method: str, path: str):
    return page.locator(f".opblock-{method}", has=page.locator(".opblock-summary-path", has_text=path)).first


def test_swagger_ui_calls_a_changing_endpoint_with_the_csrf_header(page, stack, console_errors):
    login(page, stack)
    page.goto(stack.url + "/api/v1/docs")
    expect(page.locator(".swagger-ui .info .title")).to_contain_text("LiDAR-AutoLabeler")

    me = operation(page, "get", "/api/v1/auth/me")
    me.locator(".opblock-summary").click()
    me.get_by_role("button", name="Try it out").click()
    me.get_by_role("button", name="Execute").click()
    expect(me.locator(".live-responses-table tbody .response-col_status").first).to_have_text("200")

    logout = operation(page, "post", "/api/v1/auth/logout")
    logout.locator(".opblock-summary").click()
    logout.get_by_role("button", name="Try it out").click()
    logout.get_by_role("button", name="Execute").click()
    expect(logout.locator(".live-responses-table tbody .response-col_status").first).to_have_text("200")
    assert all(c["name"] != "lal_access" for c in page.context.cookies())   # logged out for real
