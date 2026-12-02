"""The API docs page and the OpenAPI document (docs/adr/0027): vendored Swagger UI, and the two
credentials the API checks (login cookie, X-CSRF-Token) described per operation."""
import pytest

pytestmark = pytest.mark.postgres


def test_the_docs_page_uses_vendored_swagger_ui(api):
    from fastapi.testclient import TestClient

    r = TestClient(api.app).get("/api/v1/docs")
    assert r.status_code == 200 and "/static/vendor/swagger-ui-5.35.0/swagger-ui-bundle.js" in r.text
    assert "cdn." not in r.text and "script-src 'self' 'sha256-" in r.headers["content-security-policy"]
    assert TestClient(api.app).get("/static/vendor/swagger-ui-5.35.0/swagger-ui.css").status_code == 200


def test_openapi_documents_the_session_cookie_and_the_csrf_header(api):
    from fastapi.testclient import TestClient

    doc = TestClient(api.app).get("/api/v1/openapi.json").json()
    schemes = doc["components"]["securitySchemes"]
    assert schemes["csrf"] == {**schemes["csrf"], "type": "apiKey", "in": "header", "name": "X-CSRF-Token"}
    assert schemes["session"]["in"] == "cookie" and schemes["session"]["name"] == "lal_access"
    paths = doc["paths"]
    assert paths["/api/v1/auth/login"]["post"]["security"] == []
    assert paths["/api/v1/auth/refresh"]["post"]["security"] == [{"csrf": []}]
    assert paths["/api/v1/sequences"]["get"]["security"] == [{"session": []}]
    for path, method in (("/api/v1/tabs", "post"), ("/api/v1/sequences/{seq_id}", "delete"),
                         ("/api/v1/users", "post")):
        assert paths[path][method]["security"] == [{"session": [], "csrf": []}], (path, method)
    assert "security" not in paths["/healthz"]["get"]


def test_the_csrf_check_is_unchanged(api):
    api.user("anna")
    c = api.login("anna")
    r = c.http.post("/api/v1/auth/logout")                                 # cookies, no X-CSRF-Token
    assert r.status_code == 403 and r.json()["error"]["code"] == "csrf_failed"
