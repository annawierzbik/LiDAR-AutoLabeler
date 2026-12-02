"""The FastAPI application: pages, /api/v1, /healthz, /readyz (docs/adr/0016-0018).

    GET  /, /login, /annotate?sid=   pages (data only through /api/v1, after login)
    GET  /static/...                 vendored three.js and font, client.js
    GET  /api/v1/docs                OpenAPI UI (schema: /api/v1/openapi.json)

The API holds no per-session state between requests: users, sequences, tabs, sessions and jobs are
rows in PostgreSQL, the queue is Redis (Celery), frames and exports are in BlobStores. Any number
of API processes can serve the same users behind a load balancer. It therefore needs
LAL_DATABASE_URL, LAL_REDIS_URL, LAL_JWT_SECRET, LAL_SESSION_STORE=postgres and LAL_JOB_QUEUE=celery
(the workers read the same settings).
"""
from __future__ import annotations

import base64
import hashlib
import re
from collections.abc import Callable
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api import errors
from api.deps import Services
from infra.settings import Settings, get_settings

STATIC = Path(__file__).resolve().parents[1] / "web" / "static"


def check_settings(s: Settings, need_redis: bool = True) -> None:
    missing = [name for name, ok in (("LAL_DATABASE_URL", s.database_url), ("LAL_JWT_SECRET", s.jwt_secret),
                                     ("LAL_REDIS_URL", s.redis_url or not need_redis)) if not ok]
    if s.session_store != "postgres":
        missing.append("LAL_SESSION_STORE=postgres")
    if s.job_queue != "celery":
        missing.append("LAL_JOB_QUEUE=celery")
    if missing:
        raise RuntimeError("the web API needs " + ", ".join(missing) + " (docs/adr/0003)")


def make_services(settings: Settings | None = None, send: Callable[[str, str], None] | None = None,
                  ping_redis: Callable[[], None] | None = None) -> Services:
    """`send(job_id, queue)` replaces the Celery dispatch and `ping_redis` the Redis check (tests)."""
    from infra.auth import Tokens, UserStore
    from infra.celery_queue import CeleryTaskQueue
    from infra.db import make_engine
    from infra.pg_jobs import PgJobStore
    from infra.pg_sessions import PgSessionStore
    from infra.points import PointCache
    from infra.sequence_store import SequenceStore
    from infra.tabs import TabStore

    s = settings or get_settings()
    check_settings(s, need_redis=send is None)
    engine = make_engine(s.database_url)
    jobs = PgJobStore(engine, stale_seconds=s.job_stale_seconds, max_attempts=s.job_max_attempts)
    if ping_redis is None:
        def ping_redis():
            import redis

            redis.Redis.from_url(s.redis_url, socket_timeout=2, socket_connect_timeout=2).ping()
    return Services(settings=s, engine=engine, users=UserStore(engine),
                    tokens=Tokens(s.jwt_secret.get_secret_value(), s.access_token_minutes, s.refresh_token_days),
                    sessions=PgSessionStore(engine, lock_ttl=s.lock_ttl_seconds), jobs=jobs,
                    queue=CeleryTaskQueue(jobs, send=send), sequences=SequenceStore(engine), tabs=TabStore(engine),
                    ping_redis=ping_redis, point_cache=PointCache(s.point_cache_frames * 8))


def create_app(svc: Services | None = None) -> FastAPI:
    from api import routes_auth, routes_jobs, routes_sequences, routes_tabs

    app = FastAPI(title="LiDAR-AutoLabeler", version="1", openapi_url="/api/v1/openapi.json",
                  docs_url=None, redoc_url=None,
                  description="Review and correct 3D boxes proposed for LiDAR sequences. Log in with "
                              "POST /api/v1/auth/login; the cookies it sets authenticate the other calls. "
                              "Every method but GET / HEAD needs the header X-CSRF-Token (the value of the "
                              "lal_csrf cookie; the docs page adds it). Errors: {\"error\": {\"code\", "
                              "\"message\", \"details\"}}. Lists: {\"items\", \"total\", \"limit\", \"offset\"}.")
    app.openapi = lambda: _openapi_with_security(app)
    app.state.services = svc or make_services()
    errors.install(app)
    _observe(app)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    for r in (routes_auth.router, routes_sequences.router, routes_tabs.router, routes_jobs.router,
              routes_jobs.health):
        app.include_router(r)

    csp = {page: page_csp(STATIC / page)
           for page in ("home.html", "login.html", "annotate.html", "admin.html", "swagger.html")}

    @app.get("/api/v1/docs", include_in_schema=False)
    def api_docs():
        """Swagger UI from vendored files (docs/adr/0027). Behind the gateway it is served only on
        the ops host swagger.localhost; nginx answers 404 for it on the main host."""
        return FileResponse(STATIC / "swagger.html", headers={"Content-Security-Policy": csp["swagger.html"]})

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(STATIC / "home.html", headers={"Content-Security-Policy": csp["home.html"]})

    @app.get("/login", include_in_schema=False)
    def login_page():
        return FileResponse(STATIC / "login.html", headers={"Content-Security-Policy": csp["login.html"]})

    @app.get("/admin", include_in_schema=False)
    def admin_page():
        """The admin panel (docs/adr/0026). The page itself is static; its data comes from the API,
        which refuses the admin endpoints to everyone else."""
        return FileResponse(STATIC / "admin.html", headers={"Content-Security-Policy": csp["admin.html"]})

    @app.get("/annotate", include_in_schema=False)
    def annotate():
        return FileResponse(STATIC / "annotate.html", headers={"Content-Security-Policy": csp["annotate.html"]})

    return app


def _openapi_with_security(app: FastAPI) -> dict:
    """The OpenAPI document with the two credentials the API checks (docs/adr/0016): the login
    cookie, and the X-CSRF-Token header on every method but GET / HEAD. Login itself needs neither;
    refresh needs the CSRF header (its cookie is the refresh token)."""
    if app.openapi_schema:
        return app.openapi_schema
    from fastapi.openapi.utils import get_openapi

    schema = get_openapi(title=app.title, version=app.version, description=app.description, routes=app.routes)
    schemes = schema.setdefault("components", {}).setdefault("securitySchemes", {})
    schemes["session"] = {"type": "apiKey", "in": "cookie", "name": "lal_access",
                          "description": "HttpOnly cookie set by POST /api/v1/auth/login (renewed by /auth/refresh)."}
    schemes["csrf"] = {"type": "apiKey", "in": "header", "name": "X-CSRF-Token",
                       "description": "The value of the lal_csrf cookie set at login. Required on every method "
                                      "but GET / HEAD; the docs page sends it by itself."}
    for path, operations in schema.get("paths", {}).items():
        if not path.startswith("/api/v1/"):
            continue                                       # /healthz, /readyz: public
        for method, op in operations.items():
            if path == "/api/v1/auth/login":
                op["security"] = []
            elif path == "/api/v1/auth/refresh":
                op["security"] = [{"csrf": []}]
            elif method in ("get", "head"):
                op["security"] = [{"session": []}]
            else:
                op["security"] = [{"session": [], "csrf": []}]
    app.openapi_schema = schema
    return schema


_INLINE_SCRIPT = re.compile(r"<script\b[^>]*>(.*?)</script>", re.DOTALL | re.IGNORECASE)


def page_csp(path) -> str:
    """Content-Security-Policy of a page (docs/adr/0019): scripts only from this site or the page's
    own inline scripts, named by their SHA-256 (computed from the file, so it always matches);
    no eval, no plugins, no framing, requests only to this site. Inline style attributes are
    allowed (the pages use them; styles cannot run code)."""
    html = Path(path).read_text(encoding="utf-8")
    hashes = " ".join(f"'sha256-{base64.b64encode(hashlib.sha256(s.encode('utf-8')).digest()).decode()}'"
                      for s in _INLINE_SCRIPT.findall(html) if s.strip())
    script = f"'self' {hashes}".strip()
    return (f"default-src 'self'; script-src {script}; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
            "font-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; "
            "frame-ancestors 'none'")


def _observe(app: FastAPI) -> None:
    """Request id, one log line per request, the latency histogram, and GET /metrics
    (docs/adr/0023)."""
    import logging
    import time

    from fastapi import Request
    from fastapi.responses import Response
    from prometheus_client import (
        CONTENT_TYPE_LATEST,
        REGISTRY,
        CollectorRegistry,
        generate_latest,
    )

    from infra.observability import (
        REQUEST_SECONDS,
        QueueCollector,
        request_id_from,
        request_id_var,
    )

    log = logging.getLogger("api.request")
    queue_registry = CollectorRegistry(auto_describe=False)
    queue_registry.register(QueueCollector(app.state.services.engine))

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request_id_from(request.headers.get("x-request-id"))
        token = request_id_var.set(rid)
        started = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = rid
            return response
        finally:
            seconds = time.perf_counter() - started
            route = getattr(request.scope.get("route"), "path", None) or "unmatched"
            REQUEST_SECONDS.labels(request.method, route, str(status)).observe(seconds)
            log.info("request", extra={"method": request.method, "route": route, "status": status,
                                       "duration_ms": round(seconds * 1000, 1)})
            request_id_var.reset(token)

    @app.get("/metrics", include_in_schema=False)
    def metrics():
        """Prometheus text format; scraped on the internal network (nginx does not forward it)."""
        return Response(generate_latest(REGISTRY) + generate_latest(queue_registry), media_type=CONTENT_TYPE_LATEST)


def app_factory() -> FastAPI:
    """For `uvicorn --factory api.app:app_factory`: also configures the JSON logs."""
    from infra.observability import configure_logging

    configure_logging()
    return create_app()
