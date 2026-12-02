# 0027 Ops layer: operator tools on separate host names behind the gateway

Status: accepted

## Context
Operators need a database console, the object-store console, metric dashboards and the API docs.
In production these are not on the application's public address. This layer simulates how they
would be reached, without changing the normal stack.

## Decision
- **Off by default.** The tools are in `docker-compose.ops.yml` (profile `ops`):
  `docker compose -f docker-compose.yml -f docker-compose.ops.yml --profile ops up -d`. Their
  secrets are required there (`:?`) and nowhere in `docker-compose.yml`, because compose checks
  required variables in every file it reads whatever the profile: the normal stack starts without
  them (tested).
- **Tools** (pinned, with healthchecks, no published port):

  | host | tool | own login |
  |---|---|---|
  | `db.localhost` | pgAdmin `dpage/pgadmin4:9.10`, server "lal" pre-configured from `deploy/pgadmin/servers.json` without a saved password | `LAL_PGADMIN_EMAIL` / `LAL_PGADMIN_PASSWORD`; the database asks for `LAL_DB_PASSWORD` |
  | `s3.localhost` | the MinIO console that already runs in the `minio` service (port 9001) | the MinIO credentials |
  | `metrics.localhost` | Grafana `grafana/grafana:12.2.1`, provisioned with the Prometheus of ADR 0023 (uid `prometheus`) and the dashboard "LiDAR AutoLabeler" (request latency, queue length, job duration, GPU jobs) | `LAL_GRAFANA_USER` / `LAL_GRAFANA_PASSWORD` |
  | `swagger.localhost` | the API with its docs (`/api/v1/docs`, `/api/v1/openapi.json`) | the application's login |

- **Separate host names, one HTTPS port.** nginx chooses by `server_name`
  (`deploy/nginx/templates/ops.conf.template`); the app stays the default server on `localhost`.
  A host per tool keeps each tool at the root path it expects (no sub-path rewriting), keeps
  their cookies apart from the app's, and lets the gateway apply one policy per host.
  `scripts/make_dev_cert.py` puts all five names in the certificate.
- **Gateway access control, separate from the app login**, written at start by
  `deploy/nginx/ops-gate.sh`: an address allowlist (`LAL_OPS_ALLOW`; default 127.0.0.1 and the
  Docker host, i.e. the gateway of the network, from which Docker forwards published ports) and
  HTTP basic auth (`LAL_OPS_USER` / `LAL_OPS_PASSWORD`, SHA-512 crypt; the htpasswd file exists
  only inside the container). Both must pass (`satisfy all`). Without the ops layer every ops host
  answers 404. nginx does not pass its `Authorization` header to the tools.
- **Gateway auth plus each tool's own login**: the gateway keeps scanners and casual visitors away
  from tools whose login pages and unauthenticated endpoints have their own vulnerabilities; the
  tool login keeps per-person accounts and permissions inside the tool. One shared gateway
  password is not an identity, so it cannot replace them.
- **API docs moved to the ops layer.** The API serves its own Swagger UI page from vendored files
  (`web/static/vendor/swagger-ui-5.35.0`, swagger-ui-dist 5.35.0 from the npm registry, sha1
  checked; Apache-2.0) under the same hash-based CSP as the other pages. nginx answers 404 for
  `/api/v1/docs` and `/api/v1/openapi.json` on the main host. The OpenAPI document declares the
  login cookie and the `X-CSRF-Token` header per operation; the docs page fills in
  `X-CSRF-Token` from the `lal_csrf` cookie and `X-Client-Id`, so "Try it out" works on changing
  endpoints. The CSRF check of the API is unchanged (a request without the header is still 403).
- **Hiding the docs limits exposure; it is not access control.** Anyone can still call every
  endpoint on the main host. Every endpoint enforces authentication, roles and ownership itself
  (ADR 0016, 0017), and the tests check that per endpoint.

## Tests
`tests/smoke/test_ops.py` through `scripts/smoke_stack.py` (normal) and `--ops`:
- without the ops layer, every ops host answers 404;
- with it, 401 without basic auth and with a wrong password, and 200 with the right one;
- from inside the Docker network (a source outside the allowlist), 403;
- Grafana and the MinIO console refuse without their own login and accept it; Grafana's data
  source is healthy and its dashboard has the four panels;
- pgAdmin's server "lal" has no saved password;
- only nginx publishes ports.

Also `tests/test_api/test_docs.py` (OpenAPI security, vendored assets, CSRF unchanged),
`tests/e2e/test_docs_ui.py` (Swagger UI under CSP, "Try it out" on a POST) and
`tests/test_deploy` (secrets only in the ops file, pinned images, gated hosts).

## What a real deployment would use instead
- **A VPN or a private network** for the ops hosts (no public DNS), or
- **SSO in front** (an identity-aware proxy such as oauth2-proxy with the organisation's identity
  provider) giving per-person identity, MFA and an audit trail instead of one shared password,
- **TLS from a real CA**, names under a real domain, and the tools' own SSO integration (Grafana and
  pgAdmin support OAuth2 / OIDC) instead of local accounts.

## Consequences
- The shared gateway password must be rotated by hand (`.env`, restart nginx).
- Behind NAT the gateway sees the NAT address: `LAL_OPS_ALLOW` must then name the operators'
  addresses as the gateway sees them.
