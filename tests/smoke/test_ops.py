"""The ops hosts of the gateway (docs/adr/0027), run by scripts/smoke_stack.py (marker `smoke`).

Without --ops: every ops host answers 404 and the API docs are not on the main host.
With --ops: each ops host answers 401 without the gateway's basic auth (and with a wrong password),
200 with it; a source address outside the allowlist gets 403; each tool still has its own login;
Grafana has the Prometheus data source and the dashboard; pgAdmin has the lal server without a
saved password; no ops tool (nor Postgres, Redis, the MinIO API) publishes a port.
"""
from __future__ import annotations

import json
import os
from urllib.parse import urlsplit

import httpx
import pytest

pytestmark = pytest.mark.smoke

OPS = os.environ.get("LAL_SMOKE_OPS") == "1"
HOSTS = {"db.localhost": "/", "s3.localhost": "/", "metrics.localhost": "/", "swagger.localhost": "/api/v1/docs"}


@pytest.fixture(scope="module")
def port(url) -> str:
    return url.rsplit(":", 1)[1]


def get(port: str, host: str, path: str, auth=None, client: httpx.Client | None = None, **kw) -> httpx.Response:
    """GET on the gateway with the Host header of an ops host, following redirects on that host (the
    names *.localhost need no DNS here: the request goes to 127.0.0.1)."""
    c = client or httpx.Client(verify=False, timeout=30)
    for _ in range(6):
        r = c.get(f"https://127.0.0.1:{port}{path}", headers={"Host": f"{host}:{port}"}, auth=auth, **kw)
        if r.status_code not in (301, 302, 303, 307, 308):
            return r
        loc = urlsplit(r.headers["location"])
        path = (loc.path or "/") + (f"?{loc.query}" if loc.query else "")
    return r


def creds():
    return (os.environ["LAL_SMOKE_OPS_USER"], os.environ["LAL_SMOKE_OPS_PASSWORD"])


def test_the_api_docs_are_not_on_the_main_host(url):
    with httpx.Client(verify=False, timeout=30) as c:
        for path in ("/api/v1/docs", "/api/v1/openapi.json"):
            r = c.get(url + path)
            assert r.status_code == 404 and r.json()["error"]["code"] == "not_found", path
        assert c.get(url + "/api/v1/auth/me").status_code == 401          # the API itself is still there


@pytest.mark.skipif(OPS, reason="only without the ops layer")
def test_without_the_ops_layer_every_ops_host_is_404(port):
    for host, path in HOSTS.items():
        assert get(port, host, path).status_code == 404, host
        assert get(port, host, path, auth=("ops", "anything")).status_code == 404, host


@pytest.mark.skipif(not OPS, reason="needs scripts/smoke_stack.py --ops")
def test_ops_hosts_need_the_gateway_password(port):
    user, password = creds()
    for host, path in HOSTS.items():
        r = get(port, host, path)
        assert r.status_code == 401 and "Basic" in r.headers.get("www-authenticate", ""), host
        assert get(port, host, path, auth=(user, password + "x")).status_code == 401, host
        ok = get(port, host, path, auth=(user, password))
        assert ok.status_code == 200, (host, ok.status_code, ok.text[:200])
    doc = get(port, "swagger.localhost", "/api/v1/openapi.json", auth=(user, password)).json()
    assert doc["components"]["securitySchemes"]["csrf"]["name"] == "X-CSRF-Token"


@pytest.mark.skipif(not OPS, reason="needs scripts/smoke_stack.py --ops")
def test_a_source_outside_the_allowlist_is_refused(compose):
    """From inside the Docker network (the api container) the gateway sees another source address:
    403 even with the right password."""
    user, password = creds()
    code = ("import base64, ssl, urllib.request, urllib.error\n"
            "ctx = ssl.create_default_context(); ctx.check_hostname = False; ctx.verify_mode = ssl.CERT_NONE\n"
            f"auth = base64.b64encode(b'{user}:' + {password.encode()!r}).decode()\n"
            "req = urllib.request.Request('https://nginx/', headers={'Host': 'db.localhost', 'Authorization': 'Basic ' + auth})\n"
            "try:\n    print(urllib.request.urlopen(req, context=ctx).status)\n"
            "except urllib.error.HTTPError as e:\n    print(e.code)\n")
    out = compose("exec", "-T", "api", "python", "-c", code).stdout.strip()
    assert out == "403", out


@pytest.mark.skipif(not OPS, reason="needs scripts/smoke_stack.py --ops")
def test_each_tool_keeps_its_own_login(port, compose):
    gate = creds()
    with httpx.Client(verify=False, timeout=30) as c:
        # Grafana: its API refuses without its own login; logged in, the data source and the dashboard are there
        assert get(port, "metrics.localhost", "/api/search", auth=gate, client=c).status_code == 401
        r = c.post(f"https://127.0.0.1:{port}/login", headers={"Host": f"metrics.localhost:{port}"}, auth=gate,
                   json={"user": os.environ["LAL_SMOKE_GRAFANA_USER"], "password": os.environ["LAL_SMOKE_GRAFANA_PASSWORD"]})
        assert r.status_code == 200, r.text
        found = get(port, "metrics.localhost", "/api/search?query=LiDAR", auth=gate, client=c).json()
        assert [d["title"] for d in found if d["type"] == "dash-db"] == ["LiDAR AutoLabeler"]   # (also a folder of that name)
        dash = get(port, "metrics.localhost", "/api/dashboards/uid/lal-overview", auth=gate, client=c).json()
        assert [p["title"] for p in dash["dashboard"]["panels"]] == [
            "Request latency (p50 / p95)", "Queue length", "Job duration (p50 / p95)", "GPU jobs"]
        health = get(port, "metrics.localhost", "/api/datasources/uid/prometheus/health", auth=gate, client=c).json()
        assert health["status"] == "OK", health
    with httpx.Client(verify=False, timeout=30) as c:
        # MinIO console: no session without its own login; the MinIO credentials log in
        assert get(port, "s3.localhost", "/api/v1/session", auth=gate, client=c).status_code in (401, 403)
        r = c.post(f"https://127.0.0.1:{port}/api/v1/login", headers={"Host": f"s3.localhost:{port}"}, auth=gate,
                   json={"accessKey": os.environ["LAL_SMOKE_MINIO_USER"], "secretKey": os.environ["LAL_SMOKE_MINIO_PASSWORD"]})
        assert r.status_code in (200, 204), r.text
        assert get(port, "s3.localhost", "/api/v1/session", auth=gate, client=c).status_code == 200
    with httpx.Client(verify=False, timeout=30) as c:
        # pgAdmin: the browser needs its login; the API behind swagger.localhost needs the app's login
        r = c.get(f"https://127.0.0.1:{port}/browser/", headers={"Host": f"db.localhost:{port}"}, auth=gate)
        assert r.status_code in (302, 401) and (r.status_code == 401 or "/login" in r.headers["location"]), r.status_code
        assert get(port, "swagger.localhost", "/api/v1/auth/me", auth=gate, client=c).status_code == 401
    # the pre-configured server, without a saved password
    rows = compose("exec", "-T", "pgadmin", "/venv/bin/python3", "-c",
                   "import sqlite3, json; print(json.dumps(sqlite3.connect('/var/lib/pgadmin/pgadmin4.db')"
                   ".execute('select name, host, port, maintenance_db, username, save_password, password '"
                   "'from server').fetchall()))").stdout
    [server] = json.loads(rows)
    assert server[:5] == ["lal", "postgres", 5432, "lal", "lal"], rows
    assert server[5] in (0, None) and server[6] is None, rows          # no saved password (NULL or 0)


def test_only_the_gateway_publishes_ports(compose):
    rows = [json.loads(x) for x in compose("ps", "--format", "json").stdout.splitlines() if x.startswith("{")]
    published = {r["Service"]: sorted({p["PublishedPort"] for p in (r.get("Publishers") or []) if p.get("PublishedPort")})
                 for r in rows}
    assert {s for s, ports in published.items() if ports} == {"nginx"}, published
    if OPS:
        assert {"pgadmin", "grafana", "prometheus"} <= set(published)          # the ops tools run, unpublished
