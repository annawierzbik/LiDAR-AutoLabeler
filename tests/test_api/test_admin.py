"""What the admin panel (docs/adr/0026) relies on in the API: the page, refusals to non-admins,
the queue of a job, and CSRF on DELETE."""
import pytest

from tests.test_api.conftest import frames_zip

pytestmark = pytest.mark.postgres


@pytest.fixture
def people(api):
    api.user("boss", "admin")
    api.user("anna")
    return api.login("boss", "tab-cccccccc"), api.login("anna")


def test_the_admin_page_is_served_with_its_csp(api, people):
    _, anna = people
    r = anna.get("/admin")                                              # static: the data is what is protected
    assert r.status_code == 200 and "admin.html" not in r.url.path and "<h1>Admin</h1>" in r.text
    assert "script-src 'self' 'sha256-" in r.headers["content-security-policy"]


def test_annotators_get_no_admin_data(api, people):
    admin, anna = people
    assert anna.get("/api/v1/users").status_code == 403
    assert anna.post("/api/v1/users", {"username": "x", "password": "long enough 1"}).status_code == 403
    assert admin.get("/api/v1/users").json()["total"] == 2
    anna.upload(frames_zip(), "hers")
    admin.upload(frames_zip(), "boss's")
    assert [s["name"] for s in anna.get("/api/v1/sequences").json()["items"]] == ["hers"]   # only her own
    assert anna.get("/api/v1/sessions").json()["total"] == 0


def test_jobs_show_their_queue(api, people):
    admin, anna = people
    seq = anna.upload(frames_zip()).json()
    anna.post("/api/v1/tabs", {"sequence_id": seq["id"], "mode": "manual"})
    [job] = admin.get("/api/v1/jobs").json()["items"]
    assert (job["kind"], job["queue"], job["state"], job["owner_id"]) == ("open_session", "cpu", "queued", anna.user["id"])
    assert admin.post(f"/api/v1/jobs/{job['id']}/cancel").json() == {"cancelled": True}     # an admin cancels anyone's
    assert admin.get(f"/api/v1/jobs/{job['id']}").json()["state"] == "cancelled"


def test_delete_needs_the_csrf_header(api, people):
    admin, _ = people
    seq = admin.upload(frames_zip()).json()
    r = admin.http.delete(f"/api/v1/sequences/{seq['id']}")                 # cookies, but no X-CSRF-Token
    assert r.status_code == 403 and r.json()["error"]["code"] == "csrf_failed"
    assert admin.delete(f"/api/v1/sequences/{seq['id']}").status_code == 200
